#!/bin/sh
set -e

BULLET=~/git/dan/bullet/target/release/bullet-utils

DATA_PATH=/Users/dan/.cache/huggingface/hub/datasets--kelseyde--hobbes-data/snapshots/06a1960cbdbfff559c9294d8c502dc9efa28a457

OLD="$DATA_PATH/hobbes-6.vf $DATA_PATH/hobbes-7.vf $DATA_PATH/hobbes-8.vf $DATA_PATH/hobbes-9.vf $DATA_PATH/hobbes-10.vf
     $DATA_PATH/hobbes-11.vf $DATA_PATH/hobbes-12.vf $DATA_PATH/hobbes-13.vf $DATA_PATH/hobbes-15.vf $DATA_PATH/hobbes-16.vf
     $DATA_PATH/hobbes-19.vf $DATA_PATH/hobbes-20.vf $DATA_PATH/hobbes-21.vf $DATA_PATH/hobbes-23.vf $DATA_PATH/hobbes-25.vf
     $DATA_PATH/hobbes-27.vf $DATA_PATH/hobbes-31-dfrc.vf $DATA_PATH/hobbes-31-std.vf $DATA_PATH/hobbes-33-dfrc.vf
     $DATA_PATH/hobbes-36-20k.vf $DATA_PATH/hobbes-36.vf $DATA_PATH/hobbes-37-20k.vf $DATA_PATH/hobbes-38.vf
     $DATA_PATH/hobbes-38-2.vf $DATA_PATH/hobbes-42.vf"

BEST="$DATA_PATH/hobbes-42-12k-dfrc.vf $DATA_PATH/hobbes-42-12k-std-2.vf $DATA_PATH/hobbes-42-12k-std-3.vf $DATA_PATH/hobbes-46-12k.vf $DATA_PATH/hobbes-48-12k.vf"

$BULLET viribinpack interleave $OLD $BEST --output hobbes-all.vf
#rm $OLD

$BULLET viribinpack interleave $BEST --output hobbes-best.vf
#rm $BEST