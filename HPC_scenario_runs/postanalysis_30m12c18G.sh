#!/bin/bash

#SBATCH --job-name=post30m12c18G                   #This is the name of your job
#SBATCH --cpus-per-task=12                  #This is the number of cores reserved
#SBATCH --mem-per-cpu=18G              #This is the memory reserved per core.
#Total memory reserved: 705GB

# Are you sure that you need THAT much memory?

#SBATCH --time=00:30:00        #This is the time that your task will run
#SBATCH --qos=30min           #You will run in this queue

# Paths to STDOUT or STDERR files should be absolute or relative to current working directory
#SBATCH --output=stdouterr_files_visuals/myrun.oe%A_%a     #STDOUT and STDERR are written jointly to this file

#SBATCH --mail-type=END,FAIL,TIME_LIMIT
#SBATCH --mail-user=raul.hochuli@unibas.ch        #You will be notified via email when your task ends or fails

cd $HOME/OptimalPV_RH/


#Remember:
#The variable $TMPDIR points to the local hard disks in the computing nodes.
#The variable $HOME points to your home directory.
#The variable $SLURM_JOBID stores the ID number of your job.


#load your required modules below
#################################
ml purge
ml Python/3.11.5-GCCcore-13.2.0
source $HOME/OptimalPV_RH/.venv_optimalpv_rh/bin/activate


#export your required environment variables below
#################################################
export SLURM_ARRAY_TASK_ID_ENV=$SLURM_ARRAY_TASK_ID
export SLURM_ARRAY_JOB_ID_ENV=$SLURM_ARRAY_JOB_ID
export MPLBACKEND=Agg           # no display on the compute nodes: matplotlib writes the PNGs without a GUI window


#add your command lines below
#############################
export PYTHONPATH="$HOME/OptimalPV_RH:$PYTHONPATH"
# runs the __main__ block of MAIN_postanalysis.py from the project root (PostAnalysis reads data/ relative to it):
# the per-scenario loop (pvalloc_scen_list) and welfare_across_scen (BU vs. B, C) -> output in data/postanalysis/
python src/MAIN_postanalysis.py
