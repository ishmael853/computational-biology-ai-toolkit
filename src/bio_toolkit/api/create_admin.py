from getpass import getpass

from sqlalchemy.exc import SQLAlchemyError

from bio_toolkit.api.users import create_user
from bio_toolkit.persistence.config import load_database_settings
from bio_toolkit.persistence.database import (
    create_database_engine,
    create_session_factory,
)


def main() -> int:
    """Create the first administrator through an interactive trusted CLI."""
    try:
        email = input("Administrator email: ").strip()
        password = getpass("Administrator password: ")
        confirmation = getpass("Confirm administrator password: ")

        if password != confirmation:
            print("Error: passwords do not match.")
            return 1

        settings = load_database_settings()
        engine = create_database_engine(settings)

        try:
            session_factory = create_session_factory(engine)
            with session_factory() as session:
                with session.begin():
                    user = create_user(
                        session,
                        email,
                        password,
                        role="admin",
                    )
        except ValueError as exc:
            print(f"Error: {exc}")
            return 1
        except SQLAlchemyError:
            print(
                "Error: database operation failed. "
                "Check database configuration and migrations."
            )
            return 1
        else:
            print(f"Administrator account created: {user.email}")
            return 0
        finally:
            engine.dispose()
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
