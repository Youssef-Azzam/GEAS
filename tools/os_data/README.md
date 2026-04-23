# OS Data Prep Utilities

These scripts prepare OS data for the London RNM-lite pilot.

Keep OS credentials out of code and notebooks. Add rotated OS project credentials to a local `.env` file:

```powershell
OS_DATA_HUB_CREDENTIAL=<set locally>
OS_DATA_HUB_SECONDARY_CREDENTIAL=<set locally if required>
```

The current NGD Features and Downloads endpoints use the `key=` query parameter, so these scripts read the local credential value from the environment. Keep secondary credentials available only for future OS flows that explicitly require them.

Run from the repository root:

```powershell
python tools/os_data/inspect_os_gpkg.py --sample-rows 5
python tools/os_data/extract_london_boundary.py
python tools/os_data/clip_os_to_london.py
python tools/os_data/ngd_discover_collections.py
python tools/os_data/ngd_fetch_buildings_bbox.py
python tools/os_data/ngd_convert_buildings.py
```

If a local OS file is missing, list OS OpenData download candidates first:

```powershell
python tools/os_data/downloads_opendata.py BoundaryLine --format GeoPackage
python tools/os_data/downloads_opendata.py OpenUPRN --format CSV
python tools/os_data/downloads_opendata.py OpenMapLocal --area TQ --format GeoPackage
```

Then add `--download --extract` when you have picked the right candidate. Boundary-Line GeoPackage is large, so list before downloading.

The scripts default to:

```text
data/raw/os/open_roads/oproad_gb.gpkg
data/raw/os/open_uprn/os_open_uprn.csv
data/raw/os/open_uprn/os_open_uprn.gpkg
data/raw/os/openmap_local/openmap_local.gpkg
data/raw/os/boundary_line/boundary_line.gpkg
```

They also discover common fallback paths. In this workspace, the inspector already finds:

```text
data/Data/oproad_gb.gpkg
```

Expected London outputs:

```text
data/processed/os/boundary_london.parquet
data/processed/os/boundary_london_union.parquet
data/processed/os/london/boundary_london.parquet
data/processed/os/london/roads_london.parquet
data/processed/os/london/uprn_london.parquet
data/processed/os/london/buildings_london.parquet
```
