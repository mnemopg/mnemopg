import logging.config


def setup_logging(level: str = "INFO") -> None:
    logging.config.dictConfig(
        {
            "version": 1,
            # False, иначе заглушатся уже созданные логгеры (например, uvicorn)
            "disable_existing_loggers": False,
            "formatters": {
                "default": {
                    "format": "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
                },
            },
            "handlers": {
                "console": {
                    "class": "logging.StreamHandler",
                    "formatter": "default",
                    "stream": "ext://sys.stdout",  # Docker сам соберёт stdout
                },
            },
            # Корневой логгер: все остальные логгеры передают сообщения ему
            "root": {"level": level, "handlers": ["console"]},
            "loggers": {
                # Убираем собственные handlers uvicorn, чтобы формат был единым
                "uvicorn": {"handlers": [], "propagate": True},
                "uvicorn.error": {"handlers": [], "propagate": True},
                "uvicorn.access": {"handlers": [], "propagate": True},
                # SQL-запросы показываются только на уровне INFO и ниже
                "sqlalchemy.engine": {"level": "WARNING"},
            },
        }
    )
