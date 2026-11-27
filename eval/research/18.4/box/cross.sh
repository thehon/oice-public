cd /root/oice
OUT=eval/research/18.4/cross; mkdir -p $OUT
BIN=$(.venv/bin/python -c "import sys; sys.path.insert(0,\"tools\"); import eval_cell; print(eval_cell.ensure_binary())" | tail -1)
CK=eval/bridge_checkpoints; S=0000001499873280.bin
c=0
for a in s58g4m-main-s58450 s58g4m-main-s58451; do for o in s58g1m-main-s58150/$S s57c-V2Ctrl-s2003/0000000499875840.bin; do for seat in 0 1; do
  n=$a-vs-$(dirname $o)-p$((seat+1))
  taskset -c $c .venv/bin/python tools/eval_cell.py --binary "$BIN" --out $OUT/$n --weights $CK/$a/$S --opponent-weights $CK/$o --seat $seat --episodes 200 --seed 5805 > $OUT/$n.log 2>&1 &
  c=$((c+1))
done; done; done
wait; echo CROSS DONE >> /root/psro.log
