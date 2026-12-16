"""
平台项目 CRUD、数据集扫描与划分。
"""
from __future__ import annotations

import sqlite3
from typing import Any

from fastapi import APIRouter, Body, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from ..core.dataset_service import (
    assert_path_under_data_root,
    build_data_config_dict,
    class_names_from_scan,
    run_project_split,
    sanitize_upload_relative_path,
    scan_labelme_class_counts,
)
from ..core.run_artifacts import preserve_existing_splits, split_lock

try:
    from ..core.hf_import import HfImportNotImplementedError, run_huggingface_import
except ModuleNotFoundError:
    class HfImportNotImplementedError(RuntimeError):
        pass

    def run_huggingface_import(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise HfImportNotImplementedError(
            "Hugging Face import module is not available in this checkout."
        )

router = APIRouter(prefix="/api/projects", tags=["projects"])

_store = None


def init(store: Any) -> None:
    global _store
    _store = store


class ProjectCreateRequest(BaseModel):
    name: str
    slug: str | None = None
    task_type: str = Field(default="detection", description="现阶段仅 detection")
    data_root: str | None = None


class ProjectUpdateRequest(BaseModel):
    name: str | None = None
    slug: str | None = None
    images_dir: str | None = None
    annotations_dir: str | None = None
    splits_dir: str | None = None
    class_names: list[str] | None = None
    split_ratio: list[float] | None = None
    split_seed: int | None = None


class ScanClassesResponse(BaseModel):
    classes: list[dict[str, Any]]


class SplitRequest(BaseModel):
    split_ratio: list[float] | None = None
    split_seed: int | None = None


class HfImportRequest(BaseModel):
    """从 Hugging Face Hub 导入（一期仅 detection → LabelMe）。"""

    url_or_id: str = Field(..., description="org/name 或 https://huggingface.co/datasets/... ")
    revision: str | None = Field(default=None, description="分支或 commit，默认 main")
    split_mode: str = Field(
        default="hf_native",
        description="hf_native：沿用 HF 的 train/val/test；resplit：合并后按项目比例重划",
    )
    max_samples: int | None = Field(default=2000, description="最多导入样本数（防超时）")
    config: str | None = Field(default=None, description="load_dataset 的 name / 子配置")
    adapter: str = Field(default="auto", description="auto 或 coco_objects")
    import_profile: str | None = Field(default=None, description="默认与 task_type 一致，一期仅 detection")
    trust_remote_code: bool = Field(default=False, description="是否允许数据集加载脚本（有安全风险）")


@router.get("")
def list_projects() -> list[dict[str, Any]]:
    return _store.list_projects()


@router.get("/{project_id}")
def get_project(project_id: str) -> dict[str, Any]:
    p = _store.get_project(project_id)
    if p is None:
        raise HTTPException(404, "项目不存在")
    return p


@router.post("")
def create_project(req: ProjectCreateRequest) -> dict[str, Any]:
    if req.task_type != "detection":
        raise HTTPException(400, "当前仅支持 task_type=detection")
    try:
        return _store.create_project(
            name=req.name,
            slug=req.slug,
            task_type=req.task_type,
            data_root=req.data_root,
        )
    except sqlite3.IntegrityError as e:
        if "slug" in str(e).lower():
            raise HTTPException(400, "slug 已存在，请换一个") from e
        raise HTTPException(400, f"创建失败: {e}") from e


@router.patch("/{project_id}")
def update_project(project_id: str, req: ProjectUpdateRequest) -> dict[str, Any]:
    fields = (
        req.model_dump(exclude_unset=True)
        if hasattr(req, "model_dump")
        else req.dict(exclude_unset=True)
    )
    if not fields:
        p = _store.get_project(project_id)
        if p is None:
            raise HTTPException(404, "项目不存在")
        return p
    try:
        p = _store.update_project(project_id, **fields)
    except sqlite3.IntegrityError as e:
        raise HTTPException(400, f"更新失败: {e}") from e
    if p is None:
        raise HTTPException(404, "项目不存在")
    return p


@router.delete("/{project_id}")
def delete_project(project_id: str) -> dict[str, str]:
    ok = _store.delete_project(project_id)
    if not ok:
        raise HTTPException(400, "无法删除（存在任务或为保护默认项目）")
    return {"detail": "ok"}


@router.post("/{project_id}/scan-classes", response_model=ScanClassesResponse)
def scan_classes(project_id: str) -> dict[str, Any]:
    p = _store.get_project(project_id)
    if p is None:
        raise HTTPException(404, "项目不存在")
    if p.get("task_type") != "detection":
        raise HTTPException(400, "当前仅 detection 支持扫类")
    root = _store.project_root
    data_abs = (root / p["data_root"]).resolve()
    if not data_abs.is_dir():
        raise HTTPException(400, f"数据根目录不存在: {data_abs}")
    pairs = scan_labelme_class_counts(data_abs, p["annotations_dir"])
    classes = [{"name": n, "count": c} for n, c in pairs]
    return {"classes": classes}


@router.post("/{project_id}/apply-scanned-classes")
def apply_scanned_classes(project_id: str) -> dict[str, Any]:
    """将扫描结果（频次降序）写回项目的 class_names。"""
    p = _store.get_project(project_id)
    if p is None:
        raise HTTPException(404, "项目不存在")
    root = _store.project_root
    data_abs = (root / p["data_root"]).resolve()
    names = class_names_from_scan(data_abs, p["annotations_dir"])
    if not names:
        raise HTTPException(400, "未发现任何矩形标注类别，请检查 annotations_dir")
    updated = _store.update_project(project_id, class_names=names)
    return updated or {}


@router.post("/{project_id}/import/huggingface")
def import_huggingface(project_id: str, req: HfImportRequest = Body(...)) -> dict[str, Any]:
    """从 Hugging Face 拉取检测类数据集并物化为 LabelMe JSON + 图像。"""
    p = _store.get_project(project_id)
    if p is None:
        raise HTTPException(404, "项目不存在")
    if p.get("task_type") != "detection":
        raise HTTPException(
            501,
            "当前仅支持 task_type=detection 的 HF 导入；其它类型将在后续版本提供",
        )
    root = _store.project_root
    params = req.model_dump() if hasattr(req, "model_dump") else req.dict()
    try:
        return run_huggingface_import(p, root, params)
    except HfImportNotImplementedError as e:
        raise HTTPException(501, str(e)) from e
    except RuntimeError as e:
        msg = str(e)
        if "datasets" in msg.lower() or "pip install" in msg.lower():
            raise HTTPException(503, msg) from e
        raise HTTPException(500, msg) from e
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/{project_id}/split")
def split_dataset(project_id: str, req: SplitRequest = Body(default=SplitRequest())) -> dict[str, Any]:
    with split_lock:
        p = _store.get_project(project_id)
        if p is None:
            raise HTTPException(404, "项目不存在")
        root = _store.project_root
        data_abs = (root / p["data_root"]).resolve()
        if not data_abs.is_dir():
            raise HTTPException(400, f"数据根目录不存在: {data_abs}")
        ratio = req.split_ratio or list(p.get("split_ratio") or [0.7, 0.2, 0.1])
        if abs(sum(ratio) - 1.0) > 1e-6 or len(ratio) != 3:
            raise HTTPException(400, "split_ratio 须为 [train,val,test] 且和为 1")
        seed = int(req.split_seed) if req.split_seed is not None else int(p.get("split_seed", 42))
        preserve_existing_splits(_store, p)
        result = run_project_split(
            data_root=data_abs,
            annotations_dir=p["annotations_dir"],
            splits_dir=p["splits_dir"],
            split_ratio=ratio,
            split_seed=seed,
        )
        _store.update_project(project_id, split_ratio=ratio, split_seed=seed)
        return result


_MAX_UPLOAD_FILES = 50_000


@router.post("/{project_id}/upload-dataset")
async def upload_dataset(project_id: str, files: list[UploadFile] = File(...)) -> dict[str, Any]:
    """
    将浏览器上传的文件写入项目 data_root，保留相对路径（与选择文件夹 / 拖拽一致）。
    前端应对每个文件使用 multipart 文件名作为相对路径（如 images/a.jpg）。
    """
    p = _store.get_project(project_id)
    if p is None:
        raise HTTPException(404, "项目不存在")
    if not files:
        raise HTTPException(400, "未选择任何文件")
    if len(files) > _MAX_UPLOAD_FILES:
        raise HTTPException(400, f"单次最多上传 {_MAX_UPLOAD_FILES} 个文件")

    root = _store.project_root
    data_abs = (root / p["data_root"]).resolve()
    data_abs.mkdir(parents=True, exist_ok=True)

    written = 0
    skipped = 0
    errors: list[str] = []

    for uf in files:
        raw_name = uf.filename or ""
        rel = sanitize_upload_relative_path(raw_name)
        if rel is None:
            skipped += 1
            if len(errors) < 20:
                errors.append(f"非法路径已跳过: {raw_name!r}")
            continue
        dest = data_abs / rel
        try:
            assert_path_under_data_root(data_abs, dest)
        except ValueError:
            skipped += 1
            if len(errors) < 20:
                errors.append(f"路径越界已跳过: {raw_name!r}")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            body = await uf.read()
            dest.write_bytes(body)
            written += 1
        except OSError as e:
            skipped += 1
            if len(errors) < 20:
                errors.append(f"{rel}: {e}")

    return {
        "written": written,
        "skipped": skipped,
        "data_root": p["data_root"],
        "errors": errors,
    }


@router.get("/{project_id}/data-config-preview")
def data_config_preview(project_id: str) -> dict[str, Any]:
    """供训练合并用：与 default.yaml 同结构的预览。"""
    p = _store.get_project(project_id)
    if p is None:
        raise HTTPException(404, "项目不存在")
    return {"data_config": build_data_config_dict(p, _store.project_root)}
