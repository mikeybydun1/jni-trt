#!/bin/bash

PLAN_FILE=model_2p.plan

if ! [ -f "$PLAN_FILE" ]; then
    trtexec --onnx=model_2p.onnx --minShapes=input3d:1x400x400 --optShapes=input3d:16x400x400 --maxShapes=input3d:32x400x400 --saveEngine=$PLAN_FILE
else
    echo "$PLAN_FILE exists, aborting"
fi

