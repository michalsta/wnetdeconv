# Grid search on the Magnetstein datasets e1..e9.
# Each grid runs in parallel (-j workers, default: number of CPUs) and resumes
# from an existing CSV; add -fresh to recompute. Stop with: sh stop_grid.sh
# J=${J:-$(getconf _NPROCESSORS_ONLN)}
J=${J:-12}

for s in constrained magnetstein
do
    for i in {1..9}
    do
        echo "e${i}"
        python run_magnetstein.py $i $s -md 0.3 -mpf 0.01 -ct -j $J
        python run_magnetstein.py $i $s -md 0.3 -mpf 0.001 -ct -j $J
        python run_magnetstein.py $i $s -md 0.3 -mpf 0.0 -ct -j $J
    done
done
