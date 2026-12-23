import argparse

from data_protection import email_lookup_hash
from models import User, get_main_session, init_db


def main():
    parser = argparse.ArgumentParser(description="Manage local Face Gate account roles.")
    parser.add_argument("action", choices=("promote-admin", "demote-admin"))
    parser.add_argument("email")
    args = parser.parse_args()

    init_db()
    db_session = get_main_session()
    try:
        user = db_session.query(User).filter_by(
            email_lookup_hash=email_lookup_hash(args.email.strip().lower())
        ).first()
        if not user:
            parser.error(f"No account exists for {args.email}.")
        user.role = "admin" if args.action == "promote-admin" else "student"
        db_session.commit()
        print(f"Updated {user.email} role to {user.role}.")
    finally:
        db_session.close()


if __name__ == "__main__":
    main()
