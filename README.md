# Bio-Inspired Motion–Perception Coupled Navigation for Micro Air Vehicles

This repository contains the simulation control code and AirSim configuration used in the research project **Bio-Inspired Motion-Perception Coupled Navigation for Micro Air Vehicles Using Optic Flow and Active Sensing**, conducted by Ruiqi Ouyang at UNSW.

The proposed navigation framework is inspired by the visual navigation and active sensing strategies of flying insects. It treats MAV motion not only as a means of reaching a target but also as a means of generating informative sensory observations. The framework supports reactive navigation in complex environments without requiring explicit environmental mapping.

## Navigation Framework

The implementation integrates the following components:

- **Visual perception:** Geometric optic flow and looming cues are processed into a compensated visual profile using a single forward-facing RGB-D camera with a 120° field of view divided into 32 angular sectors.
- **Obstacle avoidance (OA):** Generates forward and lateral velocity commands from the spatial distribution of optic flow to respond to local obstacle hazards.
- **Active sensing (AS):** Uses bounded circular translational motion to improve visual information when the current perceptual state is weak or ambiguous, and identifies a potential open direction for continued navigation. Discrete camera yaw reorientation is applied across the behavioral modes to maintain alignment with the direction of motion when the angular offset exceeds the specified threshold.
- **Goal-directed behavior (GDB):** Uses gas-source localization as a representative navigation task. Local gas concentration cues guide source-seeking motion, while Lévy-walk-inspired exploration is employed when the gas signal is lost.

A perception-based hierarchical behavior coordinator selects the active mode according to the following priority:

**Obstacle Avoidance → Active Sensing → Goal-Directed Behavior** (highest to lowest priority).

The selected behavior generates velocity commands for the simulated MAV through the AirSim Python API. The resulting vehicle motion changes subsequent sensory observations, completing the motion–perception feedback loop.

## Repository Contents

| File(s) | Description |
| :--- | :--- |
| Python control script(s) | Implementation of the navigation framework, sensory processing, behavior coordination and MAV motion control. |
| `settings.json` | AirSim vehicle and sensor configuration used in the simulation experiments. |

## Simulation Requirements

The framework was developed and evaluated using the following software environment:

| Component | Version / configuration |
| :--- | :--- |
| Operating system | Ubuntu 20.04 LTS |
| Simulation engine | Unreal Engine 4.27 |
| Robotics simulator | Microsoft AirSim |
| Programming language | Python 3.10 |
| Control interface | AirSim Python API |
| Vehicle model | AirSim SimpleFlight multirotor |

## Getting Started

1. Install Unreal Engine **4.27** and set up AirSim integration with a compatible multirotor simulation environment.
2. Set up a **Python 3.10** environment and install the AirSim Python API and any additional Python packages required by the provided control scripts.
3. Place the provided `settings.json` in the AirSim settings directory used by your installation. Back up any existing configuration before replacing it.
4. Launch the Unreal Engine simulation environment and start the AirSim simulator.
5. Run the appropriate Python control script to connect to AirSim and execute the navigation framework.

The provided configuration and control code should be used together to maintain consistency with the experimental setup. Depending on the environment, additional Unreal Engine assets or Blueprint configurations may be required.

## Simulation Environments and Reproducibility

The Unreal Engine simulation environments used in this research are not included in this repository. The experiments were conducted in environments including narrow corridors, random obstacle fields, wall-gap scenarios, and integrated gas-source localization missions.

If you would like further information about the simulation environments, environment configuration, experimental setup, or other resources required to reproduce the reported experiments, please contact **Ruiqi Ouyang**, the repository maintainer. Further environment information can be provided upon request.

## Citation

If you use this code, or build upon the methods implemented in this repository in your research, please cite the following paper:

> R. Ouyang, M. A. Garratt, M. V. Srinivasan, and S. Ravi, “Optic Flow Guidance for Micro Air Vehicles (MAVs) based on Bio-mimetic Active Sensing,” in 2026 23rd International Conference on Ubiquitous Robots (UR), 2026, pp. 75–82. doi: 10.1109/UR69537.2026.11626777.

DOI: [10.1109/UR69537.2026.11626777](https://doi.org/10.1109/UR69537.2026.11626777)

### BibTeX

```bibtex
@inproceedings{ouyang2026opticflow,
  author    = {Ouyang, R. and Garratt, M. A. and Srinivasan, M. V. and Ravi, S.},
  title     = {Optic Flow Guidance for Micro Air Vehicles (MAVs) based on Bio-mimetic Active Sensing},
  booktitle = {2026 23rd International Conference on Ubiquitous Robots (UR)},
  year      = {2026},
  pages     = {75--82},
  doi       = {10.1109/UR69537.2026.11626777}
}
```

## Contact

For questions about the code, simulation setup, or research methodology, please contact Ruiqi Ouyang via the repository maintainer's GitHub profile.
