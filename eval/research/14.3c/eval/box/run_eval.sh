#!/bin/bash
cd /root/oice
echo "EVAL start $(date -u +%FT%TZ)" >> /root/drive.log
WAVE=48 bash eval/research/14.3c/eval-run.sh > /root/eval_run.out 2>&1
echo "EVAL_RC=$? $(date -u +%FT%TZ)" >> /root/drive.log
.venv/bin/python eval/research/14.3c/eval_summary.py > /root/eval_summary.out 2>&1
echo "SUMMARY_RC=$? $(date -u +%FT%TZ)" >> /root/drive.log
