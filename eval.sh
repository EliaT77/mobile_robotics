#!/usr/bin/env bash
set -e

# Prevent leftover ssh -Y auth from breaking virtual display :1
unset XAUTHORITY

DEFAULT_CKPT="checkpoints_quadruped_5agents/mappo_quadruped_5agent_marl_mlp__f0be692c_26_12_14-13_51_20/checkpoints/checkpoint_10027008.pt"

if [[ $# -gt 0 && "$1" == *.pt ]]; then
    CKPT="$1"
    shift
else
    CKPT="$DEFAULT_CKPT"
fi

DISPLAY=:1 \
__GLX_VENDOR_LIBRARY_NAME=mesa \
LIBGL_ALWAYS_SOFTWARE=1 \
MESA_GL_VERSION_OVERRIDE=3.3 \
PYGLFW_LIBRARY=/usr/lib/x86_64-linux-gnu/libglfw.so.3 \
python evaluate.py --checkpoint "$CKPT" "$@"
