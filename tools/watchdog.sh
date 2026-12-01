#!/bin/bash
# watchdog.sh JOBID...  — report start/end/errors of slurm jobs; scancel a running task that is stuck.
# It EXITS on every event (start, a task leaving the queue, error, cancel, all done) so the caller is woken up; re-run it
# with the same ids to keep watching. Tasks already RUNNING when it starts are not re-announced.
# Stuck = past a 30 min grace, GPU utilisation 0 on every card AND its .out/.err not growing,
# for 4 checks in a row (5 min apart, so 20 min). A Traceback is reported as soon as it appears.
JOBS=$(echo "$@" | tr ' ' ','); declare -A start bad size tb live; first=1; event=0
while true; do
  st=$(ssh bml-head "squeue -h -r -j $JOBS -o '%i|%A|%T|%N|%R'" 2>/dev/null) || { sleep 60; continue; }
  [ -z "$st" ] && break
  gone=$(ssh bml-head "sacct -j $JOBS -n -X -P -o JobID,State" | grep -vE 'COMPLETED|RUNNING|PENDING|CANCELLED by' )
  for g in $gone; do [ -n "${tb[${g%%|*}]:-}" ] && continue; tb[${g%%|*}]=1; [ $first = 1 ] && continue; echo "$(date +%m/%d\ %H:%M) failed: $g"; event=1; done
  while IFS='|' read -r id raw state node reason; do
    [ -z "$id" ] && continue
    if [ "$state" = PENDING ] && [[ "$reason" == *DependencyNeverSatisfied* ]] && [ -z "${tb[$id]:-}" ]; then
      echo "$(date +%m/%d\ %H:%M) dependency failed, cannot run: $id — cancelling"; ssh bml-head "scancel $id"; tb[$id]=1; event=1; continue; fi
    [ "$state" = RUNNING ] || continue
    now=$(date +%s)
    if [ -z "${start[$id]:-}" ]; then start[$id]=$now; bad[$id]=0; [ $first = 1 ] || { echo "$(date +%m/%d\ %H:%M) started: $id $node"; event=1; }; fi
    logs=$(ssh bml-head "scontrol show job $raw | sed -n 's/^ *Std\(Out\|Err\)=//p' | tr '\n' ' '")
    s=$(ssh bml-head "cat $logs 2>/dev/null | wc -c")
    if [ -z "${tb[$id]:-}" ] && ssh bml-head "grep -q Traceback $logs 2>/dev/null"; then
      echo "$(date +%m/%d\ %H:%M) error: $id"; ssh bml-head "grep -h -A3 -E 'Error|error:' $logs | tail -6"; tb[$id]=1; event=1; fi
    if [ $(( now - start[$id] )) -gt 1800 ]; then
      util=$(ssh bml-head "timeout 60 srun --jobid=$raw --overlap nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null" | paste -sd+ | bc 2>/dev/null)
      if [ "${util:-0}" = 0 ] && [ "$s" = "${size[$id]:-}" ]; then bad[$id]=$(( bad[$id] + 1 )); else bad[$id]=0; fi
      if [ "${bad[$id]}" -ge 4 ]; then
        echo "$(date +%m/%d\ %H:%M) stuck -> cancelling: $id ($node) — GPU 0% and no log change for 20 min"
        ssh bml-head "timeout 60 srun --jobid=$raw --overlap ps -u jonghoon -o etime,stat,cmd 2>/dev/null | grep -v ps | cut -c1-120 | tail -4; scancel $id"; bad[$id]=0; event=1; fi
    fi
    size[$id]=$s
  done <<< "$st"
  ids=$(cut -d'|' -f1 <<< "$st")
  for k in "${!live[@]}"; do
    grep -qxF "$k" <<< "$ids" || { echo "$(date +%m/%d\ %H:%M) finished: $k"; unset "live[$k]"; event=1; }
  done
  for i in $ids; do live[$i]=1; done
  first=0
  [ $event = 1 ] && { ssh bml-head "sacct -j $JOBS -n -X -o JobID%14,State,Elapsed,NodeList"; exit 0; }
  sleep 300
done
echo "$(date +%m/%d\ %H:%M) all finished:"; ssh bml-head "sacct -j $JOBS -n -X -o JobID%14,State,Elapsed,NodeList"
