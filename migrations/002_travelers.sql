-- Traveler accounts (username + hashed PIN). Run after 001_init.sql.
create table if not exists travelers (
    user_id          uuid primary key,
    username         text        not null unique check (username ~ '^[a-z0-9_.-]{3,30}$'),
    display_name     text        not null,
    pin_hash         text        not null,
    failed_attempts  int         not null default 0,
    locked_until     timestamptz,
    created_at       timestamptz not null default now()
);

alter table travelers enable row level security;
