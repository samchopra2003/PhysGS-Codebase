set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

python "$SCRIPT_DIR/sam_pipeline.py"
python "$SCRIPT_DIR/vlm_pipeline.py"
python "$SCRIPT_DIR/segment_pipeline.py"
python "$SCRIPT_DIR/recon_pipeline.py"
python "$SCRIPT_DIR/estimate_property_pipeline.py"
python "$SCRIPT_DIR/evaluation.py"
