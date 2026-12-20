"""Public contract for Warp's local tools. Validate on both sides of IPC."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Alias = Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,47}$")]
FileName = Annotated[str, Field(min_length=1, max_length=2048)]
JobID = Annotated[str, Field(pattern=r"^j_[0-9a-f]{32}$")]
PlanID = Annotated[str, Field(pattern=r"^p_[0-9a-f]{32}$")]
Key = Annotated[str, Field(pattern=r"^[A-Za-z0-9][a-zA-Z0-9_.-]{0,119}$")]
Digest = Annotated[str, Field(pattern=r"^sha256:[a-f0-9]{64}$")]
Format = Literal[
    "project", "ply", "splat", "camera_csv", "camera_npz", "coverage_csv", "dataset_zip", "png"
]
Op = Literal["generate", "convert"]
Vec3 = Annotated[list[float], Field(min_length=3, max_length=3)]
SceneName = Annotated[str, Field(min_length=1, max_length=48, pattern=r'^[^<>:"/\\|?*\x00-\x1f]+$')]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class SourceSpec(Record):
    """Relative paths are resolved under an input alias, or reuse a completed job ID."""

    kind: Literal["video", "photos", "colmap", "reuse", "model", "project", "edit"]
    root: Alias = "captures"
    path: FileName | None = None
    paths: Annotated[list[FileName], Field(min_length=12, max_length=10000)] | None = None
    job_id: JobID | None = None
    projection: Literal["perspective", "equirectangular"] | None = None
    views: int | None = Field(None, ge=12, le=3000)
    positions: int | None = Field(None, ge=12, le=500)
    long_edge_px: int | None = Field(None, ge=320, le=4096)
    start_seconds: float | None = Field(None, ge=0, le=1.0e8)
    end_seconds: float | None = Field(None, gt=0, le=1.0e8)
    focal_px: float | None = Field(None, ge=1, le=1.0e6)
    focal_y_px: float | None = Field(None, ge=1, le=1.0e6)
    horizontal_fov_deg: float | None = Field(None, gt=1, lt=179)
    principal_px: Annotated[list[float], Field(min_length=2, max_length=2)] | None = None
    adaptive: bool | None = None
    strict_registration: bool | None = None
    balance_exposure: bool | None = None
    hide_operator: bool | None = None
    component_id: Key | None = None
    photo_root: FileName | None = None
    seed_limit: int | None = Field(None, ge=32, le=2000000)
    rebuild_seed: bool | None = None

    @model_validator(mode="after")
    def check_route(self):
        if sum(x is not None for x in (self.path, self.paths, self.job_id)) != 1:
            raise ValueError("Supply exactly one path, ordered photo list or saved job ID.")
        if self.job_id and self.kind != "reuse":
            raise ValueError("Only saved-camera reuse accepts a source job ID.")
        if self.paths and self.kind != "photos":
            raise ValueError("Only a photo sequence accepts paths.")
        common = {"root", "kind", "path", "paths", "job_id"}
        optics = {
            "focal_px",
            "focal_y_px",
            "principal_px",
            "horizontal_fov_deg",
            "strict_registration",
        }
        images = {"long_edge_px", "views"}
        allowed = {
            "photos": images | optics,
            "video": images
            | optics
            | {
                "projection",
                "start_seconds",
                "end_seconds",
                "adaptive",
                "balance_exposure",
                "positions",
                "hide_operator",
            },
            "colmap": images | {"component_id", "photo_root", "seed_limit", "rebuild_seed"},
        }
        bad = set(self.model_dump(exclude_none=True)) - common - allowed.get(self.kind, set())
        if bad:
            raise ValueError("Unsupported source options: " + ", ".join(sorted(bad)))
        if self.focal_y_px and not self.focal_px:
            raise ValueError("Specify focal_px before focal_y_px.")
        if self.horizontal_fov_deg and self.focal_px:
            raise ValueError("Use either field of view or focal length.")
        if self.projection == "perspective" and (self.positions or self.hide_operator is not None):
            raise ValueError("positions and hide_operator require a stitched panorama.")
        return self


class Training(Record):
    engine: Literal["warpspeed", "brush"] = "warpspeed"
    profile: Literal["Preview", "Fast", "Balanced", "Fine", "Auto Train", "Custom"] = "Balanced"
    steps: int | None = Field(None, ge=1, le=2147483647)
    splat_limit: int | None = Field(None, ge=50000, le=5500000)
    auto_splat: bool | None = None
    spatial_mode: Literal["auto", "off", "force"] | None = None
    protect_surfaces: bool | None = None
    surface_recovery: Literal["bounded", "off", "original"] | None = None
    save: Literal["final_only", "checkpoints"] | None = None
    checkpoint_interval: int | None = Field(None, ge=50, le=2147483647)
    keep_all: bool = False
    sh_degree: int | None = Field(None, ge=0, le=3)
    resolution_px: int | None = Field(None, ge=320, le=4096)


class Delivery(Record):
    root: Alias = "results"
    name: SceneName = "Scan"
    formats: Annotated[list[Format], Field(min_length=1, max_length=8)] | None = None


class Crop(Record):
    shape: Literal["box", "sphere"]
    center: Vec3
    keep: Literal["inside", "outside"] = "inside"
    size: Vec3 | None = None
    angles_deg: Vec3 | None = None
    diameter: float | None = Field(None, ge=1.0e-6, le=1.0e9)

    @model_validator(mode="after")
    def check_shape(self):
        if any(abs(x) > 1.0e9 for x in self.center):
            raise ValueError("Center outside supported range.")
        if self.shape == "box":
            if (
                not self.size
                or self.diameter is not None
                or any(not 1.0e-6 <= x <= 1.0e9 for x in self.size)
            ):
                raise ValueError("A box needs three positive full lengths.")
            if any(abs(x) > 360 for x in self.angles_deg or []):
                raise ValueError("Use angles between -360 and 360.")
        elif self.diameter is None or self.size or self.angles_deg:
            raise ValueError("A sphere requires a diameter and has no angles.")
        return self


class Filters(Record):
    volume: Crop | None = None
    min_opacity: float = Field(0.0, ge=0.0, le=1.0)
    exclude_estimated: bool = False
    selected_only: bool = False
    active_layer_only: bool = False


class Plan(Record):
    source: SourceSpec
    operation: Op = "generate"
    training: Training | None = None
    delivery: Delivery = Field(default_factory=Delivery)
    filters: Filters | None = None

    @model_validator(mode="after")
    def check_plan(self):
        if (self.operation == "convert") != (self.source.kind in ("model", "edit", "project")):
            raise ValueError(
                "Use convert for existing models and generate for a capture or camera solve."
            )
        if self.operation == "convert" and self.training is not None:
            raise ValueError("Conversion does not accept training parameters.")
        if self.operation == "generate" and self.filters is not None:
            raise ValueError("Request a filtered derivative with warp_export after training.")
        return self


class Submit(Record):
    plan_id: PlanID
    expected_digest: Digest
    idempotency_key: Key


class Lookup(Record):
    job_id: JobID


class Status(Lookup):
    cursor: int = Field(0, ge=0, le=2**53 - 1)
    wait_ms: int = Field(0, ge=0, le=10000)


class Listing(Record):
    state: (
        Literal[
            "queued",
            "running",
            "publishing",
            "succeeded",
            "partial",
            "failed",
            "cancelled",
            "cancelling",
            "interrupted",
        ]
        | None
    ) = None
    cursor: int | None = Field(None, ge=0, le=2**53 - 1)
    limit: int = Field(20, ge=1, le=50)


class Export(Lookup):
    artifact_id: Key
    format: Format
    idempotency_key: Key
    filters: Filters | None = None


SCHEMAS = {
    "warp_capabilities": Record,
    "warp_plan": Plan,
    "warp_submit": Submit,
    "warp_status": Status,
    "warp_list_jobs": Listing,
    "warp_artifacts": Lookup,
    "warp_finish": Lookup,
    "warp_cancel": Lookup,
    "warp_export": Export,
}
