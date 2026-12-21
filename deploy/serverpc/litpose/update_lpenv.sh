#!/bin/bash

# Update the litpose env and the iblvideo repository installed in it
envpath="$HOME/Documents/PYTHON/envs/litpose/bin/activate"
parent_path=$( cd "$(dirname "${BASH_SOURCE[0]}")" ; pwd -P )

# Make sure the local iblvideo repository (editable install) is up to date
repo=$(source "$envpath" ; cd /tmp ; python -c "import iblvideo, pathlib; print(pathlib.Path(iblvideo.__file__).parents[1])")
if [ -d "$repo/.git" ]; then
  pushd "$repo"
  git checkout -f master -q
  git reset --hard -q
  git fetch
  LOCAL=$(git rev-parse @)
  REMOTE=$(git rev-parse "@{u}")
  if [ "$LOCAL" != "$REMOTE" ]; then
    echo "Updating iblvideo"
    git pull
  else
    echo "iblvideo is up-to-date"
  fi
  popd
else
  echo "WARNING: no iblvideo git repository found for the litpose env; not updating iblvideo"
fi

/bin/bash "$parent_path/../crontab/update_iblenv.sh" "$envpath"
