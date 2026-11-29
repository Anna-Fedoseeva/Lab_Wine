from pydantic import ValidationError

from src.config import load_config

config = load_config()

print("Конфигурация успешно загружена!")
print(config.model_dump())

invalid_cases = [
    {"training": {"chunk_size": 0}},
    {"data": {"test_size": 1.5}},
    {"variant": "99_Unknown"},
]

for case in invalid_cases:
    try:
        data = config.model_dump()
        for section, values in case.items():
            if isinstance(values, dict):
                data[section].update(values)
            else:
                data[section] = values

        type(config).model_validate(data)
        print(f"ОШИБКА: случай не отклонён: {case}")

    except ValidationError:
        print(f"Успешно отклонён: {case}")
