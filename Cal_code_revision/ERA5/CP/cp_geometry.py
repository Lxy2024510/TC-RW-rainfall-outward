"""Shared spherical grid extraction, ported from the server MSWEP RUN1."""
import numpy as np
import pandas as pd

EARTH_RADIUS_KM = 6371.0
RADIUS_KM = 500.0

def normalize_longitude(lon):
    """
    Normalize longitude to [-180, 180).
    """
    lon = float(lon)

    return ((lon + 180.0) % 360.0) - 180.0

def angular_lon_difference(lon_array, center_lon):
    """
    Calculate the shortest signed longitude difference.

    The returned values are in [-180, 180).
    """
    return (
        (lon_array - center_lon + 180.0)
        % 360.0
    ) - 180.0

def calculate_grid_area_km2(
    lat_centers,
    d_lat_deg,
    d_lon_deg,
):
    """
    Calculate exact spherical areas for regular latitude-longitude
    grid cells.

    The area formula is:

        R^2 * delta_lon *
        abs(sin(lat_north) - sin(lat_south))

    The returned unit is square kilometres.
    """
    half_dlat = d_lat_deg / 2.0

    lat_north = np.minimum(
        90.0,
        lat_centers + half_dlat,
    )

    lat_south = np.maximum(
        -90.0,
        lat_centers - half_dlat,
    )

    lat_north_rad = np.radians(
        lat_north
    )

    lat_south_rad = np.radians(
        lat_south
    )

    d_lon_rad = np.radians(
        d_lon_deg
    )

    return (
        EARTH_RADIUS_KM ** 2
        * d_lon_rad
        * np.abs(
            np.sin(lat_north_rad)
            - np.sin(lat_south_rad)
        )
    )

def calculate_distance_grid_km(
    lat_values,
    lon_values,
    center_lat,
    center_lon,
):
    """
    Calculate great-circle distances from grid-cell centres to a
    TC centre using the Haversine formula.
    """
    grid_lat_rad = np.radians(
        lat_values[:, None]
    )

    grid_lon_rad = np.radians(
        lon_values[None, :]
    )

    center_lat_rad = np.radians(
        center_lat
    )

    center_lon_rad = np.radians(
        center_lon
    )

    dlat = (
        grid_lat_rad
        - center_lat_rad
    )

    dlon = (
        grid_lon_rad
        - center_lon_rad
        + np.pi
    ) % (2.0 * np.pi) - np.pi

    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(center_lat_rad)
        * np.cos(grid_lat_rad)
        * np.sin(dlon / 2.0) ** 2
    )

    a = np.clip(
        a,
        0.0,
        1.0,
    )

    c = 2.0 * np.arcsin(
        np.sqrt(a)
    )

    return EARTH_RADIUS_KM * c

def extract_tc_grid(
    precipitation,
    all_lat,
    all_lon,
    all_area_by_lat,
    d_lat_deg,
    d_lon_deg,
    center_lat,
    center_lon,
):
    """
    Extract every CP grid cell whose centre is within 500 km
    of the TC centre.
    """
    center_lon = normalize_longitude(
        center_lon
    )

    radius_lat_deg = np.degrees(
        RADIUS_KM
        / EARTH_RADIUS_KM
    )

    lat_margin_deg = (
        radius_lat_deg
        + d_lat_deg / 2.0
        + 0.05
    )

    lat_candidate_mask = (
        np.abs(
            all_lat - center_lat
        )
        <= lat_margin_deg
    )

    lat_indices = np.flatnonzero(
        lat_candidate_mask
    )

    if lat_indices.size == 0:
        raise RuntimeError(
            "No candidate latitude cells were found."
        )

    candidate_lat = all_lat[
        lat_indices
    ]

    max_abs_lat = min(
        89.999,
        float(
            np.max(
                np.abs(candidate_lat)
            )
        ),
    )

    cos_lat = np.cos(
        np.radians(max_abs_lat)
    )

    if cos_lat <= 1e-6:
        lon_candidate_mask = np.ones(
            all_lon.shape,
            dtype=bool,
        )

    else:
        lon_margin_deg = (
            radius_lat_deg
            / cos_lat
            + d_lon_deg / 2.0
            + 0.05
        )

        if lon_margin_deg >= 180.0:
            lon_candidate_mask = np.ones(
                all_lon.shape,
                dtype=bool,
            )

        else:
            lon_difference = (
                angular_lon_difference(
                    all_lon,
                    center_lon,
                )
            )

            lon_candidate_mask = (
                np.abs(lon_difference)
                <= lon_margin_deg
            )

    lon_indices = np.flatnonzero(
        lon_candidate_mask
    )

    if lon_indices.size == 0:
        raise RuntimeError(
            "No candidate longitude cells were found."
        )

    candidate_lon = all_lon[
        lon_indices
    ]

    distance_grid = (
        calculate_distance_grid_km(
            candidate_lat,
            candidate_lon,
            center_lat,
            center_lon,
        )
    )

    radius_mask = (
        distance_grid
        <= RADIUS_KM
    )

    if not radius_mask.any():
        raise RuntimeError(
            "No grid-cell centres were found within 500 km."
        )

    precip_subset = (
        precipitation.isel(
            lat=lat_indices,
            lon=lon_indices,
        )
        .load()
        .values
    )

    precip_subset = np.asarray(
        precip_subset,
        dtype=np.float32,
    )

    expected_shape = (
        len(candidate_lat),
        len(candidate_lon),
    )

    if precip_subset.shape != expected_shape:
        raise RuntimeError(
            "Unexpected precipitation subset shape: "
            f"{precip_subset.shape}; expected {expected_shape}."
        )

    lat_grid = np.broadcast_to(
        candidate_lat[:, None],
        distance_grid.shape,
    )

    lon_grid = np.broadcast_to(
        candidate_lon[None, :],
        distance_grid.shape,
    )

    area_by_lat = all_area_by_lat[lat_indices]

    area_grid = np.broadcast_to(
        area_by_lat[:, None],
        distance_grid.shape,
    )

    selected_lat = (
        lat_grid[radius_mask]
    )

    selected_lon = (
        lon_grid[radius_mask]
    )

    selected_precip = (
        precip_subset[radius_mask]
    )

    selected_distance = (
        distance_grid[radius_mask]
    )

    selected_area = (
        area_grid[radius_mask]
    )

    # Unit conversion:
    # mm * km^2 * 1000 = m^3
    rain_volume_m3 = (
        selected_precip.astype(
            np.float64
        )
        * selected_area.astype(
            np.float64
        )
        * 1000.0
    )

    result = pd.DataFrame(
        {
            "LAT": selected_lat.astype(
                np.float32
            ),
            "LON": selected_lon.astype(
                np.float32
            ),
            "PRECIP_3H": (
                selected_precip.astype(
                    np.float32
                )
            ),
            "DIST_KM": (
                selected_distance.astype(
                    np.float32
                )
            ),
            "AREA_KM2": (
                selected_area.astype(
                    np.float32
                )
            ),
            "RAIN_VOLUME_M3": (
                rain_volume_m3.astype(
                    np.float64
                )
            ),
        }
    )

    result = result.sort_values(
        "DIST_KM",
        kind="mergesort",
    ).reset_index(
        drop=True
    )

    return result
