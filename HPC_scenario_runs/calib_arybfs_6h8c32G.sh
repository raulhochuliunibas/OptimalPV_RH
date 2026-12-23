#!/bin/bash

#SBATCH --job-name=calib_arybfs_2h8c32G                   #This is the name of your job
#SBATCH --cpus-per-task=8                  #This is the number of cores reserved
#SBATCH --mem-per-cpu=32G              #This is the memory reserved per core.
#Total memory reserved: 256GB

# Are you sure that you need THAT much memory?

#SBATCH --time=06:00:00        #This is the time that your task will run
#SBATCH --qos=6hours           #You will run in this queue

# Paths to STDOUT or STDERR files should be absolute or relative to current working directory
##SBATCH --output=stdouterr_files/myrun.oe%j     # (disabled, relative to the sbatch submit dir) STDOUT and STDERR are written jointly to this file
#SBATCH --output=/scicore/home/krysiak/hocrau00/OptimalPV_RH/HPC_scenario_runs/stdouterr_files_calibration/myrun.oe%j     #STDOUT and STDERR are written jointly to this file; folder must exist before sbatch

#You selected an array of jobs from 1 to 2139 with 50 simultaneous jobs
#SBATCH --array=1-2139%200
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
export SLURM_JOB_ID_ENV=$SLURM_JOB_ID

#add your command lines below
#############################
export PYTHONPATH="$HOME/OptimalPV_RH:$PYTHONPATH"
$(head -$SLURM_ARRAY_TASK_ID HPC_scenario_runs/calib_ary_bfs_launch_2139nbfs.cmd | tail -1)


