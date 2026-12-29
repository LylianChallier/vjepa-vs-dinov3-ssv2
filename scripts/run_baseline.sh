#!/usr/bin/env bash
# Baseline linéaire complète sur la VM. À lancer dans tmux, avec RECVIS_DATA défini :
#
#   bash scripts/run_baseline.sh estimate durée prévue, sans rien lancer
#   bash scripts/run_baseline.sh search   recherches LR x WD : mean, concat, puis middle (sans la val)
#   bash scripts/run_baseline.sh final    3 seeds évaluées sur la val, avec les réglages trouvés
#   bash scripts/run_baseline.sh          les deux ; s'arrête avant la val si un choix est au bord
#
# Les arguments suivants vont à src.sweep, à l'identique pour la recherche et les runs finaux :
#   bash scripts/run_baseline.sh all --set "sweep.lr=[3.0e-4, 1.0e-3, 3.0e-3, 1.0e-2, 3.0e-2]"
#
# Notification à la fin, même en cas d'échec : export NTFY_TOPIC=<nom secret>, puis s'abonner à
# https://ntfy.sh/<nom secret> (appli ou navigateur). Service public : qui connaît le nom peut lire.
#
# Sans GPU, le script refuse de démarrer ; ALLOW_CPU=1 pour forcer.
set -euo pipefail
cd "$(dirname "$0")/.."

mode="${1:-all}"
if [ $# -gt 0 ]; then shift; fi
case "$mode" in
  estimate | search | final | all) ;;
  *) echo "mode inconnu : $mode (attendu : estimate, search, final ou all)" >&2; exit 2 ;;
esac

: "${RECVIS_DATA:?non défini. Sur la VM : export RECVIS_DATA=/mnt/data/ssv2}"
export PATH="$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1
encoders=dinov3,dinov3_cls,vjepa_img,vjepa
mkdir -p logs

if [ "${ALLOW_CPU:-0}" != 1 ] &&
  ! uv run python -c "import sys, torch; sys.exit(not torch.cuda.is_available())"; then
  echo "Aucun GPU utilisable par torch : vérifier nvidia-smi, ou ALLOW_CPU=1 pour forcer." >&2
  exit 1
fi

notify() { # appelé à toute sortie du script, avec son code de retour
  local code=$? status
  case "$code" in
    0) status="terminé" ;;
    3) status="arrêté avant la val, choix au bord de la grille" ;;
    130) status="interrompu" ;;
    *) status="ÉCHEC, code $code" ;;
  esac
  echo "=== $(date '+%F %T')  $mode : $status, $((SECONDS / 60)) min"
  if [ -n "${NTFY_TOPIC:-}" ]; then
    curl -fsS --max-time 10 -d "$mode : $status, $((SECONDS / 60)) min" \
      "https://ntfy.sh/$NTFY_TOPIC" >/dev/null || echo "notification non envoyée" >&2
  fi
}
trap notify EXIT

sweep() { # sweep <log> <arguments de src.sweep>
  local log="$1"
  shift
  echo "=== $(date '+%F %T')  $log"
  uv run python -m src.sweep --config configs/baseline.yaml "$@" 2>&1 | tee "$log"
}

if [ "$mode" = estimate ]; then
  sweep logs/estimate.log --encoders "$encoders" --heads mean,concat --estimate "$@"
  sweep logs/estimate_middle.log --encoders dinov3,dinov3_cls --heads middle --estimate "$@"
  exit 0
fi

if [ "$mode" != final ]; then
  sweep logs/baseline_search.log --encoders "$encoders" --heads mean,concat "$@"
  sweep logs/middle_search.log --encoders dinov3,dinov3_cls --heads middle "$@"
fi

if [ "$mode" = all ] && grep -q "AU BORD DE LA GRILLE" logs/baseline_search.log; then
  echo "Arrêt avant la val : un choix est au bord de la grille (logs/baseline_search.log)." >&2
  echo "Élargir la grille pour tous les encodeurs et relancer, ou lancer le mode final." >&2
  exit 3
fi

if [ "$mode" != search ]; then
  sweep logs/baseline_final.log --encoders "$encoders" --heads mean,concat --final "$@"
fi
