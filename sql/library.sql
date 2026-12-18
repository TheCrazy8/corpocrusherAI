-- Account-owned model presets and small text knowledge datasets.
-- Model weights remain on the user's device or Hugging Face, not Supabase.
create table public.model_library (
  user_id uuid not null default auth.uid() references auth.users(id) on delete cascade,
  slot smallint not null check (slot between 1 and 32),
  repo text not null check (char_length(repo) between 1 and 200 and repo ~ '^[A-Za-z0-9][A-Za-z0-9_.-]*(/[A-Za-z0-9][A-Za-z0-9_.-]*)?$'),
  revision text not null check (revision = 'main' or revision ~ '^[a-f0-9]{40}$'),
  dtype text not null check (dtype in ('q8','q4','q4f16','fp16','fp32','bnb4','int8','uint8')),
  device text not null check (device in ('wasm','webgpu')),
  created_at timestamptz not null default now(),
  primary key (user_id,slot),
  unique (user_id,repo,revision,dtype,device)
);
create table public.dataset_library (
  user_id uuid not null default auth.uid() references auth.users(id) on delete cascade,
  slot smallint not null check (slot between 1 and 16),
  title text not null check (char_length(title) between 1 and 180),
  source text not null check (char_length(source) between 1 and 400),
  chunks jsonb not null check (
    case when jsonb_typeof(chunks)='array'
    then jsonb_array_length(chunks) between 1 and 100 and octet_length(chunks::text)<=96000
    else false end
  ),
  created_at timestamptz not null default now(),
  primary key (user_id,slot)
);
alter table public.model_library enable row level security;
alter table public.dataset_library enable row level security;
revoke all on public.model_library,public.dataset_library from public,anon,authenticated;
grant select,insert,delete on public.model_library,public.dataset_library to authenticated;
create policy model_library_read on public.model_library for select to authenticated using ((select auth.uid())=user_id);
create policy model_library_insert on public.model_library for insert to authenticated with check ((select auth.uid())=user_id);
create policy model_library_delete on public.model_library for delete to authenticated using ((select auth.uid())=user_id);
create policy dataset_library_read on public.dataset_library for select to authenticated using ((select auth.uid())=user_id);
create policy dataset_library_insert on public.dataset_library for insert to authenticated with check ((select auth.uid())=user_id);
create policy dataset_library_delete on public.dataset_library for delete to authenticated using ((select auth.uid())=user_id);
