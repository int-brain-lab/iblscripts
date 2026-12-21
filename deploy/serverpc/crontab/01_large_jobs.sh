#!/bin/bash

# Go to crontab dir
cd "$HOME/Documents/PYTHON/iblscripts/deploy/serverpc/crontab"
# Source the litpose env here. While the pose and spike sorting tasks have their own environments, the compression jobs don't
# We avoid using iblenv here, as we don't want to interfere with the small jobs etc. The litpose env has everything needed
# for the video compression
lpenv="$HOME/Documents/PYTHON/envs/litpose/"
mpcienv="$HOME/Documents/PYTHON/envs/mpci/"
iblsortenv="$HOME/Documents/PYTHON/SPIKE_SORTING/ibl-sorter/.venv"
source "$iblenv/bin/activate"

# Print "<env label> <venv path>" for each installed task environment. Tasks are routed to an
# environment label by their executable, see ibllib.pipes.routing.ROUTES and ENV_PATHS.
list_task_envs() {
  "$lpenv/bin/python" -c "from ibllib.pipes.routing import installed_envs, env_path
for env in installed_envs()[1:]: print(env, env_path(env))"
}

# Set cuda env: prefer the /usr/local/cuda symlink created by the nvidia installer,
# fall back to the highest versioned cuda-X.Y directory found in /usr/local/.
# by order of preference: 11.8, then 11.2, then highest found.
if [ -e /usr/local/cuda/bin ]; then
  CUDA_PATH=/usr/local/cuda
elif [ -e /usr/local/cuda-11.8/bin ]; then
  CUDA_PATH=/usr/local/cuda-11.8
elif [ -e /usr/local/cuda-11.2/bin ]; then
  CUDA_PATH=/usr/local/cuda-11.2
else
  # Fall back to the highest installed version
  CUDA_PATH=$(ls -d /usr/local/cuda-* 2>/dev/null | sort -V | tail -1)
fi
if [ -z "$CUDA_PATH" ]; then
  echo "WARNING: no CUDA installation found in /usr/local/ — spike sorting and pose estimation will fail"
else
  export PATH=$CUDA_PATH/bin:$PATH
  export LD_LIBRARY_PATH=$CUDA_PATH/lib64:$CUDA_PATH/extras/CUPTI/lib64:$LD_LIBRARY_PATH
  echo "Using CUDA at $CUDA_PATH ($(readlink -f $CUDA_PATH))"
fi

# we set the initial last_update to 24 hours ago to force an update on first run
last_update=$(( SECONDS - 86400 ))
last_run=$(( SECONDS - 86400 ))

while true; do
  # Every six hours (or after service restart) check if any packages in the environments need updating
  if  (( $(( SECONDS - last_update )) > 43200 )); then
    printf "\nChecking litpose env for updates\n"
    ../litpose/update_lpenv.sh
    if [ -d "$iblsortenv" ]; then
      printf "\nChecking iblsort env for updates\n"
      ../iblsorter/update_iblsorter.sh
    fi
    # check optional mpci env installed
    if [ -d "$mpcienv" ]; then
      printf "\nChecking mpci env for updates\n"
      ../mesoscope/update_mpci_env.sh
      source "$lpenv/bin/activate"
    fi
    last_update=$SECONDS
  fi
  # Every 5 minutes we run the large jobs
  if  (( $(( SECONDS - last_run )) > 300 )); then
    last_run=$SECONDS
    printf "\nGrabbing next large job from the queue\n"
    # Large tasks in the base environment. the litpose env has everything needed for these, e.g. video compression
    source "$lpenv/bin/activate"
    python large_jobs.py
    deactivate
    # Switch to each installed task environment (e.g. iblsorter, mpci, litpose) to run its
    # tasks if next in the queue
    # NB: the list is read from fd 3 so that the tasks can't consume it from stdin (e.g. ffmpeg)
    while read -r env venv <&3; do
      source "$venv/bin/activate"
      python large_jobs.py --env "$env"
      deactivate
    done 3< <(list_task_envs)
  fi
  # Repeat
  sleep 5
done
