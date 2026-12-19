# Verified Weight-Space Programming

## Reproduce the experiments

Use Linux or WSL with Git and Python 3.12 (including `venv`). The script uses the saved network weights and recorded LLM responses to reproduce all six studies on CPU. No GPU or API key is required.

```bash
git clone https://github.com/ezafrir/verified-weight-space-programming.git
cd verified-weight-space-programming
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash reproduce.sh
```

**Successful run:**

```text
PASS: 18 numerical files reproduced with zero service calls.
PASS: project receipt validation
```

The script saves the regenerated files in `experiments/reproduced/` and checks them against the published results in `results/`.

## References

OpenAI, “The Hugging Face incident and the road ahead,”
Aug. 26, 2026. [Online]. Available: https://openai.com/index/
hugging-face-incident-and-the-road-ahead/.

R. Takehi, J. Teoh, A. Zhang, and O. Khattab, “Sparks of Weight
Space Programming: LLMs Can Natively Read & Write Neural Network
Weights,” 2026.
