-- Apply once in the Supabase SQL Editor of a NEW project.
begin;
create table public.conversations (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null default auth.uid() references auth.users(id) on delete cascade,
  title text not null check (char_length(title) between 1 and 100),
  created_at timestamptz not null default now(),
  unique (id,user_id)
);
create table public.messages (
  id bigint generated always as identity primary key,
  conversation_id uuid not null,
  user_id uuid not null default auth.uid(),
  role text not null check(role in ('user','assistant')),
  content text not null check(char_length(content) between 1 and 16000),
  models text[] not null default '{}',
  created_at timestamptz not null default now(),
  foreign key(conversation_id,user_id) references public.conversations(id,user_id) on delete cascade
);
create index conversations_owner_created on public.conversations(user_id,created_at desc);
create index messages_owner_conversation on public.messages(user_id,conversation_id,id desc);
alter table public.conversations enable row level security;
alter table public.messages enable row level security;
revoke all on public.conversations,public.messages from public,anon,authenticated;
grant select,insert,delete on public.conversations,public.messages to authenticated;
grant update(title) on public.conversations to authenticated;
grant usage,select on sequence public.messages_id_seq to authenticated;
create policy conversation_read on public.conversations for select to authenticated using ((select auth.uid())=user_id);
create policy conversation_insert on public.conversations for insert to authenticated with check ((select auth.uid())=user_id);
create policy conversation_delete on public.conversations for delete to authenticated using ((select auth.uid())=user_id);
create policy conversation_rename on public.conversations for update to authenticated using ((select auth.uid())=user_id) with check ((select auth.uid())=user_id);
create policy message_read on public.messages for select to authenticated using ((select auth.uid())=user_id);
create policy message_insert on public.messages for insert to authenticated with check ((select auth.uid())=user_id);
create policy message_delete on public.messages for delete to authenticated using ((select auth.uid())=user_id);
commit;
