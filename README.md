This repository will soon contain the data, code, and instructions to reproduce the experiments of the paper 

P. Dhara and D. Romero, ["Learning the channel gain from anywhere to anywhere via cross-environment transformer estimators,"](https://arxiv.org/abs/2605.08211) IEEE Global Commun. Conf., Macau (China), Dec. 2026.

# Instructions

After cloning the repository (channel_gain_map_estimation), follow the following instructions:
```markdown
```

```bash
cd gsim
git submodule init
git submodule update
cd ..
bash gsim/install.sh


cd common
python grid_utilities_setup.py build
python grid_utilities_setup.py install
cd ..
```


### Set data visualizer, Mayavi
Set whether to use Mayavi (https://docs.enthought.com/mayavi/mayavi/) or not in the gsim_conf.py

### Set appropriate branch in gsim

```bash
cd gsim
git switch flexible_training
cd ..
```

One may need to install additional packages through pip or conda. 

## Run experiment
The methods ExperimentSet.experiment_xxxx in the experiments.cg_map_exeriments.py file are for different experiments. For example, experiment_3215 plots the true and estimated tomographic maps. To run an experiment experiment_xxxx, execute the following:

`python run_experiment.py xxxx`

where xxxx can be 3215, 4113, etc.

## Citation
If our code is helpful in your research or work, please cite our paper: "Learning the channel gain from anywhere to anywhere via cross-environment transformer estimators."

### Contact
Please feel free to contact us by email if you have any issues in running the code.
