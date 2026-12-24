from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "c4e91a7d2b60"
down_revision: str | Sequence[str] | None = "b7c42e91d603"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("experiment_runs") as batch_op:
        batch_op.alter_column(
            "started_at",
            existing_type=sa.DateTime(timezone=True),
            nullable=True,
        )
        batch_op.add_column(
            sa.Column(
                "attempt_count",
                sa.Integer(),
                server_default=sa.text("0"),
                nullable=False,
            )
        )
        batch_op.add_column(
            sa.Column(
                "max_attempts",
                sa.Integer(),
                server_default=sa.text("3"),
                nullable=False,
            )
        )
        batch_op.add_column(
            sa.Column(
                "available_at",
                sa.DateTime(timezone=True),
                server_default=sa.text("CURRENT_TIMESTAMP"),
                nullable=False,
            )
        )
        batch_op.add_column(sa.Column("worker_id", sa.String(100), nullable=True))
        batch_op.add_column(
            sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True)
        )
        batch_op.add_column(
            sa.Column("cancel_requested_at", sa.DateTime(timezone=True), nullable=True)
        )
        batch_op.create_check_constraint(
            "ck_experiment_runs_attempt_count",
            "attempt_count >= 0 AND max_attempts >= 1 "
            + "AND attempt_count <= max_attempts",
        )
        batch_op.create_index(
            "ix_experiment_runs_queue",
            ["status", "available_at", "created_at"],
        )
        batch_op.create_index(
            "ix_experiment_runs_lease",
            ["status", "lease_expires_at"],
        )


def downgrade() -> None:
    op.execute(
        sa.text(
            "UPDATE experiment_runs "
            "SET started_at = COALESCE(started_at, created_at, CURRENT_TIMESTAMP) "
            "WHERE started_at IS NULL"
        )
    )
    with op.batch_alter_table("experiment_runs") as batch_op:
        batch_op.drop_index("ix_experiment_runs_lease")
        batch_op.drop_index("ix_experiment_runs_queue")
        batch_op.drop_constraint(
            "ck_experiment_runs_attempt_count",
            type_="check",
        )
        batch_op.drop_column("cancel_requested_at")
        batch_op.drop_column("lease_expires_at")
        batch_op.drop_column("worker_id")
        batch_op.drop_column("available_at")
        batch_op.drop_column("max_attempts")
        batch_op.drop_column("attempt_count")
        batch_op.alter_column(
            "started_at",
            existing_type=sa.DateTime(timezone=True),
            nullable=False,
        )
