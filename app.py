from pathlib import Path
import io
import json

import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage
from PIL import Image
import streamlit as st
import folium
from folium.raster_layers import ImageOverlay
from streamlit_folium import st_folium


# ---------------------------------------------------------------------
# ForestWatch dashboard configuration
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="ForestWatch | Forest Change Monitor",
    page_icon="🌳",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_DIR = Path(__file__).resolve().parent
CHANGE_DIR = PROJECT_DIR / "change_detection_v1"
OUTPUT_DIR = PROJECT_DIR / "change_detection_v2"

S2_2021_PATH = PROJECT_DIR / "s2_2021_composite.tif"
LOSS_RAW_PATH = CHANGE_DIR / "candidate_forest_loss_model_comparison.tif"
GAIN_RAW_PATH = CHANGE_DIR / "candidate_forest_gain_model_comparison.tif"
PATCHES_PATH = OUTPUT_DIR / "forest_change_patches.csv"
SUMMARY_PATH = OUTPUT_DIR / "filtered_change_summary.json"

# Notebook 05 used 8-connectivity.
CONNECTIVITY_8 = np.ones((3, 3), dtype=np.uint8)


# ---------------------------------------------------------------------
# Cached data loaders
# ---------------------------------------------------------------------
@st.cache_data(show_spinner="Loading satellite imagery...")
def load_rgb_preview(path_str: str, max_side: int = 1200):
    """Read a downsampled natural-colour RGB image from the 2021 composite."""
    path = Path(path_str)
    with rasterio.open(path) as src:
        # Notebook 01 band order: B2, B3, B4, B8, B11, B12.
        # Natural colour: B4, B3, B2.
        scale = min(1.0, max_side / max(src.height, src.width))
        out_h = max(1, int(src.height * scale))
        out_w = max(1, int(src.width * scale))

        red = src.read(3, out_shape=(out_h, out_w), resampling=rasterio.enums.Resampling.average).astype(np.float32)
        green = src.read(2, out_shape=(out_h, out_w), resampling=rasterio.enums.Resampling.average).astype(np.float32)
        blue = src.read(1, out_shape=(out_h, out_w), resampling=rasterio.enums.Resampling.average).astype(np.float32)

        bounds = src.bounds
        crs = src.crs

    def stretch(band):
        finite = np.isfinite(band)
        if not finite.any():
            return np.zeros(band.shape, dtype=np.float32)
        lo, hi = np.percentile(band[finite], [2, 98])
        if hi <= lo:
            return np.zeros(band.shape, dtype=np.float32)
        return np.clip((band - lo) / (hi - lo), 0, 1)

    rgb = np.dstack([stretch(red), stretch(green), stretch(blue)])
    rgb = (rgb * 255).astype(np.uint8)
    return rgb, [[bounds.bottom, bounds.left], [bounds.top, bounds.right]], str(crs)


@st.cache_data(show_spinner="Loading change masks...")
def load_raw_change_masks(loss_path_str: str, gain_path_str: str):
    with rasterio.open(loss_path_str) as loss_src:
        loss_arr = loss_src.read(1, masked=True)
        profile = loss_src.profile.copy()
        transform = loss_src.transform
        crs = loss_src.crs
        bounds = loss_src.bounds
        shape = loss_src.shape

    with rasterio.open(gain_path_str) as gain_src:
        gain_arr = gain_src.read(1, masked=True)
        assert gain_src.shape == shape, "Loss/gain raster dimensions do not match."
        assert gain_src.transform == transform, "Loss/gain raster transforms do not match."
        assert gain_src.crs == crs, "Loss/gain raster CRS does not match."

    valid = (~np.ma.getmaskarray(loss_arr)) & (~np.ma.getmaskarray(gain_arr))
    loss = (np.asarray(loss_arr.filled(0)) > 0) & valid
    gain = (np.asarray(gain_arr.filled(0)) > 0) & valid
    overlap = loss & gain
    loss[overlap] = False
    gain[overlap] = False
    return loss, gain, profile, transform, bounds, crs


@st.cache_data(show_spinner="Filtering connected patches...")
def filter_mask(mask: np.ndarray, min_pixels: int):
    labels, n_components = ndimage.label(mask, structure=CONNECTIVITY_8)
    if n_components == 0:
        return np.zeros(mask.shape, dtype=bool)
    sizes = np.bincount(labels.ravel())
    keep = sizes >= int(min_pixels)
    keep[0] = False
    return keep[labels]


@st.cache_data(show_spinner="Loading patch statistics...")
def load_patch_table(path_str: str):
    path = Path(path_str)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(show_spinner="Loading summary...")
def load_summary(path_str: str):
    path = Path(path_str)
    if not path.exists():
        return {}
    with open(path, "r") as f:
        return json.load(f)


def geodesic_pixel_area_ha(transform, row, col):
    """Approximate representative pixel area, consistent with Notebook 05."""
    from pyproj import Geod
    geod = Geod(ellps="WGS84")
    x_left, y_top = rasterio.transform.xy(transform, row, col, offset="ul")
    x_right, y_bottom = rasterio.transform.xy(transform, row, col, offset="lr")
    area_m2, _ = geod.polygon_area_perimeter(
        [x_left, x_right, x_right, x_left],
        [y_top, y_top, y_bottom, y_bottom],
    )
    return abs(area_m2) / 10000.0


def rgba_overlay(mask, color, max_side=1200, alpha=205):
    """Downsample a boolean mask and return a transparent RGBA overlay."""
    h, w = mask.shape
    scale = min(1.0, max_side / max(h, w))
    out_h, out_w = max(1, int(h * scale)), max(1, int(w * scale))

    # Nearest-neighbour sampling preserves the binary nature of the mask.
    row_idx = np.linspace(0, h - 1, out_h).astype(int)
    col_idx = np.linspace(0, w - 1, out_w).astype(int)
    small = mask[np.ix_(row_idx, col_idx)]

    rgba = np.zeros((out_h, out_w, 4), dtype=np.uint8)
    rgba[small, 0] = color[0]
    rgba[small, 1] = color[1]
    rgba[small, 2] = color[2]
    rgba[small, 3] = alpha
    return rgba


def add_map_layers(rgb, bounds, loss_mask, gain_mask, show_rgb, show_loss, show_gain):
    center_lat = (bounds[0][0] + bounds[1][0]) / 2
    center_lon = (bounds[0][1] + bounds[1][1]) / 2
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=11,
        tiles="CartoDB positron",
        control_scale=True,
    )

    if show_rgb:
        ImageOverlay(
            image=rgb,
            bounds=bounds,
            opacity=1.0,
            name="2021 Sentinel-2 RGB",
            interactive=False,
            cross_origin=False,
            zindex=1,
        ).add_to(m)

    if show_loss:
        loss_rgba = rgba_overlay(loss_mask, (235, 45, 45))
        ImageOverlay(
            image=loss_rgba,
            bounds=bounds,
            opacity=1.0,
            name="Candidate forest loss (red)",
            interactive=False,
            cross_origin=False,
            zindex=3,
        ).add_to(m)

    if show_gain:
        gain_rgba = rgba_overlay(gain_mask, (30, 115, 245))
        ImageOverlay(
            image=gain_rgba,
            bounds=bounds,
            opacity=1.0,
            name="Candidate forest gain (blue)",
            interactive=False,
            cross_origin=False,
            zindex=4,
        ).add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    return m


# ---------------------------------------------------------------------
# Main interface
# ---------------------------------------------------------------------
st.title("🌳 ForestWatch")
st.caption("Satellite-based forest-cover mapping and exploratory change detection | Rondônia, Brazilian Amazon")

st.info(
    "Research/demo note: red and blue areas are **candidate** forest change inferred from "
    "2021 and 2022 U-Net predictions. They are not independently verified deforestation "
    "or forest recovery."
)

required = [S2_2021_PATH, LOSS_RAW_PATH, GAIN_RAW_PATH]
missing = [p for p in required if not p.exists()]

if missing:
    st.error("Some required files are missing. Check the folder structure below.")
    st.code(
        "ForestWatch/\n"
        "├── app.py\n"
        "├── s2_2021_composite.tif\n"
        "├── change_detection_v1/\n"
        "│   ├── candidate_forest_loss_model_comparison.tif\n"
        "│   └── candidate_forest_gain_model_comparison.tif\n"
        "└── change_detection_v2/\n"
        "    ├── forest_change_patches.csv\n"
        "    └── filtered_change_summary.json"
    )
    st.write("Missing:")
    for p in missing:
        st.write(f"- `{p}`")
    st.stop()

try:
    rgb, map_bounds, rgb_crs = load_rgb_preview(str(S2_2021_PATH))
    loss_raw, gain_raw, loss_profile, transform, change_bounds, change_crs = load_raw_change_masks(
        str(LOSS_RAW_PATH), str(GAIN_RAW_PATH)
    )
except Exception as exc:
    st.exception(exc)
    st.stop()

if str(change_crs) != "EPSG:4326" or str(rgb_crs) != "EPSG:4326":
    st.error("This dashboard currently expects the project rasters to use EPSG:4326.")
    st.write(f"RGB CRS: {rgb_crs}; change-mask CRS: {change_crs}")
    st.stop()

# Check that the map layers cover the same extent.
if not np.allclose(
    [map_bounds[0][0], map_bounds[0][1], map_bounds[1][0], map_bounds[1][1]],
    [change_bounds.bottom, change_bounds.left, change_bounds.top, change_bounds.right],
    atol=1e-5,
):
    st.warning("RGB and change-mask extents differ slightly. Confirm alignment in the source notebooks.")

with st.sidebar:
    st.header("Map controls")
    threshold = st.select_slider(
        "Minimum connected patch size",
        options=[1, 10, 25, 50, 100, 250],
        value=100,
        help="8-connected components smaller than this number of pixels are hidden.",
    )
    st.caption(f"At the AOI's approximate pixel area, {threshold} pixels is about {threshold * 0.009776:.2f} ha.")

    show_rgb = st.checkbox("Show 2021 Sentinel-2 RGB", value=True)
    show_loss = st.checkbox("Show candidate forest loss", value=True)
    show_gain = st.checkbox("Show candidate forest gain", value=True)

    st.divider()
    st.caption("Map overlays are downsampled for browser performance. Downloaded source GeoTIFFs retain their original resolution.")

with st.spinner(f"Applying {threshold}-pixel connected-component filter..."):
    loss_filtered = filter_mask(loss_raw, int(threshold))
    gain_filtered = filter_mask(gain_raw, int(threshold))

# Approximate area consistent with Notebook 05's representative-pixel approach.
pixel_area_ha = geodesic_pixel_area_ha(
    transform, loss_raw.shape[0] // 2, loss_raw.shape[1] // 2
)
loss_area_ha = int(loss_filtered.sum()) * pixel_area_ha
gain_area_ha = int(gain_filtered.sum()) * pixel_area_ha

st.subheader("Change overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Candidate loss area", f"{loss_area_ha:,.1f} ha", help="After selected patch-size filter; not verified deforestation.")
c2.metric("Candidate gain area", f"{gain_area_ha:,.1f} ha", help="After selected patch-size filter; not verified forest recovery.")
c3.metric("Loss patches", f"{ndimage.label(loss_filtered, structure=CONNECTIVITY_8)[1]:,}")
c4.metric("Gain patches", f"{ndimage.label(gain_filtered, structure=CONNECTIVITY_8)[1]:,}")

st.subheader("Interactive map")
st.markdown(
    "Use the layer control in the map to toggle overlays. Red = candidate loss; blue = candidate gain."
)

map_obj = add_map_layers(
    rgb, map_bounds, loss_filtered, gain_filtered,
    show_rgb, show_loss, show_gain
)
st.components.v1.html(map_obj.get_root().render(), height=680, scrolling=False)

st.divider()
st.subheader("Candidate change patches")

patches = load_patch_table(str(PATCHES_PATH))
if patches.empty:
    st.warning("Patch CSV not found. Run Notebook 05 to generate forest_change_patches.csv.")
else:
    # Notebook 05's CSV contains patches >= 25 pixels. Apply the selected threshold
    # to the saved patch rows for thresholds >= 25. For threshold 1 or 10, the CSV
    # cannot show smaller components, so clearly label that limitation.
    if threshold >= 25:
        table = patches[patches["pixel_count"] >= threshold].copy()
        st.caption(f"Showing patches with at least {threshold} pixels.")
    else:
        table = patches.copy()
        st.caption(
            "The patch CSV was generated with a 25-pixel minimum. For thresholds of 1 or 10, "
            "the map includes smaller patches, but this table only includes patches >=25 pixels."
        )

    if not table.empty:
        type_filter = st.multiselect(
            "Patch type",
            options=["candidate_loss", "candidate_gain"],
            default=["candidate_loss", "candidate_gain"],
        )
        table = table[table["change_type"].isin(type_filter)]

        min_area = st.number_input(
            "Minimum patch area (ha)",
            min_value=0.0,
            value=0.0,
            step=0.5,
        )
        table = table[table["area_ha_approx"] >= min_area]

        display_cols = [
            "change_type", "pixel_count", "area_ha_approx",
            "centroid_longitude", "centroid_latitude",
        ]
        st.dataframe(
            table[display_cols].sort_values("area_ha_approx", ascending=False),
            use_container_width=True,
            hide_index=True,
        )

        csv_bytes = table.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download filtered patch table (CSV)",
            data=csv_bytes,
            file_name="forestwatch_filtered_patches.csv",
            mime="text/csv",
        )
    else:
        st.info("No patches match the current filters.")

st.divider()
st.subheader("About this analysis")
st.markdown(
    """
- **Imagery:** Sentinel-2 surface reflectance, 2021 and 2022 seasonal composites.
- **Segmentation:** six-band U-Net trained using WorldCover 2021-derived forest labels.
- **Change detection:** comparison of the 2021 and 2022 U-Net forest predictions.
- **Patch filtering:** 8-connected component filtering; the threshold is a visualization/noise-reduction setting.
- **Important limitation:** 2021 predictions are not independent of training, labels are weak labels, and detected change has not been validated against independent reference data or field observations.
"""
)
