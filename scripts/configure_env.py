"""Создать локальный .env с секретами для Docker Compose, не переписывая существующий."""

from getpass import getpass
from pathlib import Path
from secrets import token_urlsafe

from pwdlib import PasswordHash


def main() -> None:
    target = Path(__file__).resolve().parents[1] / ".env"
    if target.exists():
        raise SystemExit(
            "Файл .env уже существует. Сохраните его или измените вручную."
        )

    password = getpass("Пароль admin (от 8 символов): ")
    if len(password) < 8:
        raise SystemExit("Пароль должен содержать не менее 8 символов.")
    reader = getpass("Пароль viewer (от 8 символов; Enter — без viewer): ")
    if reader and len(reader) < 8:
        raise SystemExit("Пароль viewer должен содержать не менее 8 символов.")
    hasher = PasswordHash.recommended()
    lines = [
        "YEARPROJ_API_USERNAME=admin",
        f"YEARPROJ_API_JWT_SECRET={token_urlsafe(48)}",
        f"YEARPROJ_API_PASSWORD_HASH='{hasher.hash(password)}'",
        f"POSTGRES_PASSWORD={token_urlsafe(32)}",
    ]
    if reader:
        lines.extend(
            [
                "YEARPROJ_API_READER_USERNAME=viewer",
                f"YEARPROJ_API_READER_PASSWORD_HASH='{hasher.hash(reader)}'",
            ]
        )
    # Открываем с O_EXCL и правами 0600, не заменяем существующие секреты.
    import os

    with os.fdopen(
        os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w"
    ) as file:
        file.write("\n".join(lines) + "\n")
    print(
        "Создан .env, пароли в Git не добавляются. Запустите docker compose up --build."
    )


if __name__ == "__main__":
    main()
