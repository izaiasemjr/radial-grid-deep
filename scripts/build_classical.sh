#!/usr/bin/env bash
set -Eeuo pipefail
RADIAL_PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
for tool in cmake python3 pcl_icp pcl_outlier_removal pcl_voxel_grid \
  pcl_transform_point_cloud pcl_concatenate_points_pcd pcl_mls_smoothing; do
  command -v "$tool" >/dev/null || { echo "Ferramenta ausente: $tool" >&2; exit 1; }
done
for stage in registration/cp_icp crop keypoints/radial_grid feature_extraction; do
  cmake -S "$RADIAL_PROJECT_ROOT/src/$stage" -B "$RADIAL_PROJECT_ROOT/src/$stage/build"
  cmake --build "$RADIAL_PROJECT_ROOT/src/$stage/build" --parallel "${RADIAL_BUILD_JOBS:-2}"
done
