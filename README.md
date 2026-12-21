# Integrated Pauli Noise Mitigation

Code for the NeurIPS 2025 paper [Robust Integrated Learning and Pauli Noise Mitigation for Parametrized Quantum Circuits](https://proceedings.neurips.cc/paper_files/paper/2025/hash/1502957929fc4257dd1b6daf7d869c2f-Abstract-Conference.html).

The method learns the circuit parameters and an inverse Pauli–Lindblad noise model together, so mitigation adapts when hardware noise changes during training.

## Run

```bash
pip install numpy scipy matplotlib scikit-learn qiskit qiskit-aer qiskit-ibm-runtime
python toy.py          # small 4-qubit example
python experiment.py   # main 6-qubit experiments
```

See [ImplementationDetails.md](ImplementationDetails.md) for the experimental setup and the baseline.

## Citation

```bibtex
@inproceedings{naved2025robust,
  title     = {Robust Integrated Learning and Pauli Noise Mitigation for Parametrized Quantum Circuits},
  author    = {Naved, Md Mobasshir Arshed and Xie, Wenbo and Szpankowski, Wojciech and Grama, Ananth},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {38},
  pages     = {14224--14270},
  year      = {2025},
  doi       = {10.52202/085713-0478}
}
```
