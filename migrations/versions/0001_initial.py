"""initial schema: interactions, serving_logs, experiment_assignments, ab_feedback

Revision ID: 0001
Revises:
Create Date: 2026-07-02
"""
import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "interactions",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("user_id", sa.String(128), index=True),
        sa.Column("item_id", sa.String(256), index=True),
        sa.Column("event_type", sa.String(16)),
        sa.Column("timestamp", sa.Integer),
    )
    op.create_table(
        "serving_logs",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("request_id", sa.String(64), index=True),
        sa.Column("user_id", sa.String(128), index=True),
        sa.Column("item_id", sa.String(256)),
        sa.Column("rank", sa.Integer),
        sa.Column("score", sa.Float),
        sa.Column("variant", sa.String(32), index=True),
        sa.Column("model_version", sa.String(64)),
        sa.Column("ts", sa.Integer),
    )
    op.create_table(
        "experiment_assignments",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("experiment_id", sa.String(64), index=True),
        sa.Column("user_id", sa.String(128), index=True),
        sa.Column("variant", sa.String(32)),
    )
    op.create_table(
        "ab_feedback",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("request_id", sa.String(64), index=True),
        sa.Column("user_id", sa.String(128), index=True),
        sa.Column("item_id", sa.String(256)),
        sa.Column("variant", sa.String(32), index=True),
        sa.Column("event_type", sa.String(16)),
        sa.Column("reward", sa.Float),
        sa.Column("meta", sa.Text),
    )


def downgrade() -> None:
    for t in ("ab_feedback", "experiment_assignments", "serving_logs", "interactions"):
        op.drop_table(t)
