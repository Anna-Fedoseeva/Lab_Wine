from pydantic import ValidationError

from src.lab3_config import Lab3Config, load_lab3_config

cfg = load_lab3_config()
cases = []
bad = cfg.model_dump()
bad["training"]["batch_size"] = 0
cases.append(bad)
bad = cfg.model_dump()
bad["model"]["dropout"] = 1.0
cases.append(bad)
bad = cfg.model_dump()
bad["variant"] = "unknown"
cases.append(bad)
for i, case in enumerate(cases, 1):
    try:
        Lab3Config.model_validate(case)
        raise AssertionError(f"Negative test {i} unexpectedly passed")
    except ValidationError:
        print(f"PASS: invalid configuration {i} rejected")
