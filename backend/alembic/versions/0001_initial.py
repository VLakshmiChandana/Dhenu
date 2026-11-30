"""Initial schema for Dhenu.

Creates all 14 tables with their indexes and unique constraints.

Revision ID: 0001_initial
Revises:
Create Date: 2026-10-26
"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "0001_initial"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _uuid_pk() -> sa.Column:
    return sa.Column("id", sa.String(length=36), nullable=False)


def _ts() -> list[sa.Column]:
    return [
        sa.Column("created_at", sa.DateTime(), nullable=False),
    ]


def upgrade() -> None:
    # ------------------------------------------------------------- users ---
    op.create_table(
        "users",
        _uuid_pk(),
        sa.Column("email", sa.String(length=255), nullable=False),
        sa.Column("phone", sa.String(length=20), nullable=True),
        sa.Column("full_name", sa.String(length=160), nullable=False),
        sa.Column("password_hash", sa.String(length=255), nullable=False),
        sa.Column("role", sa.String(length=12), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        *_ts(),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("email"),
        sa.UniqueConstraint("phone"),
    )
    op.create_index("ix_users_email", "users", ["email"], unique=True)
    op.create_index("ix_users_phone", "users", ["phone"], unique=True)
    op.create_index("ix_users_role", "users", ["role"], unique=False)

    # ----------------------------------------------------------- farmers ---
    op.create_table(
        "farmers",
        _uuid_pk(),
        sa.Column("user_id", sa.String(length=36), nullable=False),
        sa.Column("full_name", sa.String(length=160), nullable=False),
        sa.Column("phone", sa.String(length=20), nullable=False),
        sa.Column("village", sa.String(length=120), nullable=False),
        sa.Column("district", sa.String(length=120), nullable=False),
        sa.Column("state", sa.String(length=80), nullable=False),
        sa.Column("pincode", sa.String(length=10), nullable=True),
        sa.Column("aadhaar_hash", sa.String(length=64), nullable=True),
        sa.Column("land_area_ha", sa.Float(), nullable=True),
        sa.Column("primary_crops", sa.String(length=255), nullable=True),
        sa.Column("language", sa.String(length=8), nullable=False),
        *_ts(),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("user_id"),
    )
    op.create_index("ix_farmers_user_id", "farmers", ["user_id"], unique=True)
    op.create_index("ix_farmers_phone", "farmers", ["phone"], unique=False)
    op.create_index("ix_farmers_district", "farmers", ["district"], unique=False)
    op.create_index("ix_farmers_state", "farmers", ["state"], unique=False)
    op.create_index("ix_farmers_village", "farmers", ["village"], unique=False)
    op.create_index("ix_farmers_aadhaar_hash", "farmers", ["aadhaar_hash"], unique=False)

    # ------------------------------------------------------------ fields ---
    op.create_table(
        "fields",
        _uuid_pk(),
        sa.Column("farmer_id", sa.String(length=36), nullable=False),
        sa.Column("name", sa.String(length=120), nullable=False),
        sa.Column("area_ha", sa.Float(), nullable=False),
        sa.Column("crop", sa.String(length=60), nullable=False),
        sa.Column("variety", sa.String(length=60), nullable=True),
        sa.Column("planting_date", sa.Date(), nullable=True),
        sa.Column("harvest_date", sa.Date(), nullable=True),
        sa.Column("soil_type", sa.String(length=60), nullable=True),
        sa.Column("irrigation_type", sa.String(length=60), nullable=True),
        sa.Column("geojson", sa.Text(), nullable=True),
        sa.Column("advisory_email", sa.String(length=255), nullable=True),
        sa.Column("advisory_phone", sa.String(length=20), nullable=True),
        *_ts(),
        sa.ForeignKeyConstraint(["farmer_id"], ["farmers.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_fields_farmer_id", "fields", ["farmer_id"], unique=False)
    op.create_index("ix_fields_crop", "fields", ["crop"], unique=False)

    # ------------------------------------------------------- soil samples ---
    op.create_table(
        "soil_samples",
        _uuid_pk(),
        sa.Column("field_id", sa.String(length=36), nullable=False),
        sa.Column("ph", sa.Float(), nullable=True),
        sa.Column("ec_ds_m", sa.Float(), nullable=True),
        sa.Column("organic_carbon_pct", sa.Float(), nullable=True),
        sa.Column("n_ppm", sa.Float(), nullable=True),
        sa.Column("p_ppm", sa.Float(), nullable=True),
        sa.Column("k_ppm", sa.Float(), nullable=True),
        sa.Column("s_ppm", sa.Float(), nullable=True),
        sa.Column("zn_ppm", sa.Float(), nullable=True),
        sa.Column("fe_ppm", sa.Float(), nullable=True),
        sa.Column("texture", sa.String(length=60), nullable=True),
        sa.Column("sampled_at", sa.DateTime(), nullable=False),
        sa.Column("source", sa.String(length=40), nullable=False),
        *_ts(),
        sa.ForeignKeyConstraint(["field_id"], ["fields.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_soil_samples_field_id", "soil_samples", ["field_id"], unique=False)

    # ------------------------------------------------------ disease images ---
    op.create_table(
        "disease_images",
        _uuid_pk(),
        sa.Column("field_id", sa.String(length=36), nullable=True),
        sa.Column("farmer_id", sa.String(length=36), nullable=True),
        sa.Column("storage_key", sa.String(length=512), nullable=False),
        sa.Column("sha256", sa.String(length=64), nullable=False),
        sa.Column("captured_at", sa.DateTime(), nullable=True),
        sa.Column("lat", sa.Float(), nullable=True),
        sa.Column("lon", sa.Float(), nullable=True),
        sa.Column("device_meta", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("label_status", sa.String(length=20), nullable=False),
        *_ts(),
        sa.ForeignKeyConstraint(["field_id"], ["fields.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_disease_images_field_id", "disease_images", ["field_id"], unique=False)
    op.create_index("ix_disease_images_farmer_id", "disease_images", ["farmer_id"], unique=False)
    op.create_index("ix_disease_images_sha256", "disease_images", ["sha256"], unique=False)
    op.create_index("ix_disease_images_label_status", "disease_images", ["label_status"], unique=False)

    # -------------------------------------------------- disease predictions ---
    op.create_table(
        "disease_predictions",
        _uuid_pk(),
        sa.Column("image_id", sa.String(length=36), nullable=False),
        sa.Column("field_id", sa.String(length=36), nullable=True),
        sa.Column("model_name", sa.String(length=80), nullable=False),
        sa.Column("model_version", sa.String(length=40), nullable=False),
        sa.Column("label", sa.String(length=120), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("topk", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("severity", sa.String(length=40), nullable=True),
        sa.Column("gradcam_key", sa.String(length=512), nullable=True),
        sa.Column("is_abstained", sa.Boolean(), nullable=False),
        sa.Column("latency_ms", sa.Float(), nullable=True),
        *_ts(),
        sa.ForeignKeyConstraint(["image_id"], ["disease_images.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_disease_predictions_image_id", "disease_predictions", ["image_id"], unique=False)
    op.create_index("ix_disease_predictions_field_id", "disease_predictions", ["field_id"], unique=False)
    op.create_index("ix_disease_predictions_is_abstained", "disease_predictions", ["is_abstained"], unique=False)

    # ------------------------------------------------------ yield forecasts ---
    op.create_table(
        "yield_forecasts",
        _uuid_pk(),
        sa.Column("field_id", sa.String(length=36), nullable=False),
        sa.Column("crop", sa.String(length=60), nullable=False),
        sa.Column("season", sa.String(length=16), nullable=False),
        sa.Column("year", sa.Integer(), nullable=False),
        sa.Column("model_name", sa.String(length=80), nullable=False),
        sa.Column("model_version", sa.String(length=40), nullable=False),
        sa.Column("predicted_t_ha", sa.Float(), nullable=False),
        sa.Column("interval_lo", sa.Float(), nullable=True),
        sa.Column("interval_hi", sa.Float(), nullable=True),
        sa.Column("features_hash", sa.String(length=64), nullable=True),
        sa.Column("features", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        *_ts(),
        sa.ForeignKeyConstraint(["field_id"], ["fields.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_yield_forecasts_field_id", "yield_forecasts", ["field_id"], unique=False)
    op.create_index("ix_yield_forecasts_crop", "yield_forecasts", ["crop"], unique=False)
    op.create_index("ix_yield_forecasts_year", "yield_forecasts", ["year"], unique=False)

    # ---------------------------------------------------------- ndvi points ---
    op.create_table(
        "ndvi_points",
        _uuid_pk(),
        sa.Column("field_id", sa.String(length=36), nullable=False),
        sa.Column("observed_on", sa.Date(), nullable=False),
        sa.Column("ndvi", sa.Float(), nullable=False),
        sa.Column("evi", sa.Float(), nullable=True),
        sa.Column("cloud_pct", sa.Float(), nullable=True),
        sa.Column("source", sa.String(length=40), nullable=False),
        *_ts(),
        sa.ForeignKeyConstraint(["field_id"], ["fields.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("field_id", "observed_on"),
    )
    op.create_index("ix_ndvi_points_field_id", "ndvi_points", ["field_id"], unique=False)
    op.create_index("ix_ndvi_points_observed_on", "ndvi_points", ["observed_on"], unique=False)

    # ------------------------------------------------------- model registry ---
    op.create_table(
        "model_registry",
        _uuid_pk(),
        sa.Column("name", sa.String(length=80), nullable=False),
        sa.Column("version", sa.String(length=40), nullable=False),
        sa.Column("stage", sa.String(length=16), nullable=False),
        sa.Column("artifact_path", sa.String(length=512), nullable=False),
        sa.Column("sha256", sa.String(length=64), nullable=True),
        sa.Column("metrics", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("trained_at", sa.DateTime(), nullable=True),
        *_ts(),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("name", "version"),
    )
    op.create_index("ix_model_registry_name", "model_registry", ["name"], unique=False)
    op.create_index("ix_model_registry_version", "model_registry", ["version"], unique=False)
    op.create_index("ix_model_registry_stage", "model_registry", ["stage"], unique=False)

    # -------------------------------------------------------------- schemes ---
    op.create_table(
        "schemes",
        _uuid_pk(),
        sa.Column("code", sa.String(length=40), nullable=False),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column("level", sa.String(length=20), nullable=False),
        sa.Column("state", sa.String(length=80), nullable=True),
        sa.Column("category", sa.String(length=60), nullable=True),
        sa.Column("summary", sa.Text(), nullable=True),
        sa.Column("benefit", sa.Text(), nullable=True),
        sa.Column("eligibility_rules", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("apply_url", sa.String(length=512), nullable=True),
        sa.Column("doc_source", sa.String(length=512), nullable=True),
        sa.Column("last_verified_on", sa.DateTime(), nullable=True),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        *_ts(),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("code"),
    )
    op.create_index("ix_schemes_code", "schemes", ["code"], unique=False)
    op.create_index("ix_schemes_level", "schemes", ["level"], unique=False)
    op.create_index("ix_schemes_state", "schemes", ["state"], unique=False)
    op.create_index("ix_schemes_is_active", "schemes", ["is_active"], unique=False)

    # ------------------------------------------------------- scheme matches ---
    op.create_table(
        "scheme_matches",
        _uuid_pk(),
        sa.Column("farmer_id", sa.String(length=36), nullable=False),
        sa.Column("scheme_id", sa.String(length=36), nullable=False),
        sa.Column("score", sa.Float(), nullable=False),
        sa.Column("reasons", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        *_ts(),
        sa.ForeignKeyConstraint(["farmer_id"], ["farmers.id"]),
        sa.ForeignKeyConstraint(["scheme_id"], ["schemes.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_scheme_matches_farmer_id", "scheme_matches", ["farmer_id"], unique=False)
    op.create_index("ix_scheme_matches_score", "scheme_matches", ["score"], unique=False)

    # ------------------------------------------------------- chat sessions ---
    op.create_table(
        "chat_sessions",
        _uuid_pk(),
        sa.Column("farmer_id", sa.String(length=36), nullable=True),
        sa.Column("field_id", sa.String(length=36), nullable=True),
        sa.Column("language", sa.String(length=8), nullable=False),
        sa.Column("title", sa.String(length=200), nullable=True),
        *_ts(),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_chat_sessions_farmer_id", "chat_sessions", ["farmer_id"], unique=False)
    op.create_index("ix_chat_sessions_field_id", "chat_sessions", ["field_id"], unique=False)

    # ------------------------------------------------------- chat messages ---
    op.create_table(
        "chat_messages",
        _uuid_pk(),
        sa.Column("session_id", sa.String(length=36), nullable=False),
        sa.Column("role", sa.String(length=16), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("citations", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("retrieval_ids", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("tool_calls", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("prompt_tokens", sa.Integer(), nullable=True),
        sa.Column("completion_tokens", sa.Integer(), nullable=True),
        sa.Column("latency_ms", sa.Float(), nullable=True),
        *_ts(),
        sa.ForeignKeyConstraint(["session_id"], ["chat_sessions.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_chat_messages_session_id", "chat_messages", ["session_id"], unique=False)

    # ---------------------------------------------------------- audit logs ---
    op.create_table(
        "audit_logs",
        _uuid_pk(),
        sa.Column("user_id", sa.String(length=36), nullable=True),
        sa.Column("actor_role", sa.String(length=40), nullable=True),
        sa.Column("action", sa.String(length=80), nullable=False),
        sa.Column("entity", sa.String(length=80), nullable=True),
        sa.Column("entity_id", sa.String(length=80), nullable=True),
        sa.Column("ip", sa.String(length=64), nullable=True),
        sa.Column("meta", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        *_ts(),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_audit_logs_user_id", "audit_logs", ["user_id"], unique=False)
    op.create_index("ix_audit_logs_action", "audit_logs", ["action"], unique=False)

    # pgvector extension for the advisory embeddings (no-op if present)
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")


def downgrade() -> None:
    for table in (
        "audit_logs",
        "chat_messages",
        "chat_sessions",
        "scheme_matches",
        "schemes",
        "model_registry",
        "ndvi_points",
        "yield_forecasts",
        "disease_predictions",
        "disease_images",
        "soil_samples",
        "fields",
        "farmers",
        "users",
    ):
        op.drop_table(table)
