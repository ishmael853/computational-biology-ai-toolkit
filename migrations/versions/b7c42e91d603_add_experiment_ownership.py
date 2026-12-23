from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "b7c42e91d603"
down_revision: str | Sequence[str] | None = "0f9aefb5a839"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("experiments") as batch_op:
        batch_op.add_column(sa.Column("owner_id", sa.Uuid(), nullable=True))
        batch_op.create_foreign_key(
            "fk_experiments_owner_id_users",
            "users",
            ["owner_id"],
            ["id"],
            ondelete="RESTRICT",
        )
        batch_op.create_index("ix_experiments_owner_id", ["owner_id"])


def downgrade() -> None:
    with op.batch_alter_table("experiments") as batch_op:
        batch_op.drop_index("ix_experiments_owner_id")
        batch_op.drop_constraint(
            "fk_experiments_owner_id_users",
            type_="foreignkey",
        )
        batch_op.drop_column("owner_id")
