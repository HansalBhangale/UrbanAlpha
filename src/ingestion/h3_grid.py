from pathlib import Path
import yaml
import h3
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Polygon
from pyproj import Transformer


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def bbox_to_h3_cells(bbox: list[float], res: int) -> set[str]:
    """Convert [min_lat, min_lon, max_lat, max_lon] into H3 v4 cell IDs."""
    min_lat, min_lon, max_lat, max_lon = bbox
    outer = [
        (min_lat, min_lon),
        (min_lat, max_lon),
        (max_lat, max_lon),
        (max_lat, min_lon),
    ]
    poly = h3.LatLngPoly(outer)
    return set(h3.h3shape_to_cells(poly, res))


def cell_to_shapely(cell: str) -> Polygon:
    """Convert an H3 cell boundary (lat, lon) to a Shapely Polygon (lon, lat)."""
    boundary = h3.cell_to_boundary(cell)
    return Polygon([(lon, lat) for lat, lon in boundary])


def build_mmr_grid(cfg: dict) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    res = cfg["spatial"]["h3_resolution"]
    corridors = cfg["spatial"]["corridors"]

    transformer = Transformer.from_crs(
        cfg["spatial"]["crs_geographic"],
        cfg["spatial"]["crs_metric"],
        always_xy=True,
    )

    cell_records = {}
    for corridor_name, bbox in corridors.items():
        cells = bbox_to_h3_cells(bbox, res)
        for cell in cells:
            if cell in cell_records:
                continue  # Keep first corridor assignment on overlaps
            lat, lon = h3.cell_to_latlng(cell)
            utm_x, utm_y = transformer.transform(lon, lat)
            cell_records[cell] = {
                "h3_id": cell,
                "corridor": corridor_name,
                "lat": lat,
                "lon": lon,
                "utm_x": utm_x,
                "utm_y": utm_y,
                "geometry": cell_to_shapely(cell),
            }

    hex_gdf = gpd.GeoDataFrame(
        list(cell_records.values()),
        crs=cfg["spatial"]["crs_geographic"],
    ).sort_values(["corridor", "h3_id"]).reset_index(drop=True)

    # Build 1-ring spatial adjacency edges for the base graph
    valid_cells = set(hex_gdf["h3_id"])
    coord_lookup = hex_gdf.set_index("h3_id")[["utm_x", "utm_y"]].to_dict("index")

    edges = []
    for src in valid_cells:
        neighbors = h3.grid_disk(src, 1)
        for dst in neighbors:
            if dst == src or dst not in valid_cells:
                continue
            dx = coord_lookup[src]["utm_x"] - coord_lookup[dst]["utm_x"]
            dy = coord_lookup[src]["utm_y"] - coord_lookup[dst]["utm_y"]
            dist_km = float(np.hypot(dx, dy) / 1000.0)
            edges.append({
                "src_h3": src,
                "dst_h3": dst,
                "edge_type": "spatial_neighbor",
                "euclidean_km": round(dist_km, 3),
            })

    edges_df = pd.DataFrame(edges)
    return hex_gdf, edges_df


def main():
    cfg = load_config()
    hex_gdf, edges_df = build_mmr_grid(cfg)

    hex_out = Path(cfg["paths"]["hexes_parquet"])
    edge_out = Path(cfg["paths"]["base_edges_parquet"])
    hex_out.parent.mkdir(parents=True, exist_ok=True)

    hex_gdf.to_parquet(hex_out, index=False)
    edges_df.to_parquet(edge_out, index=False)

    print(f"Generated {len(hex_gdf)} H3 Res-{cfg['spatial']['h3_resolution']} hexes across MMR.")
    print(hex_gdf["corridor"].value_counts().to_string())
    print(f"\nSaved {len(edges_df)} directed base graph edges -> {edge_out}")


if __name__ == "__main__":
    main()