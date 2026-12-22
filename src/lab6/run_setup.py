"""Создаёт версии моделей и начальный registry.json."""

from src.lab6.registry import registry

if __name__ == "__main__":
    registry.bootstrap()
    print("Registry initialized:", registry.active_version)
    for item in registry.list_versions():
        print(item["version"], item["status"], item["hash"])
