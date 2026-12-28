-- FinSafe Advisor의 회원 정보. Supabase의 SQL Editor에 통째로 붙여 넣고 Run을 누른다. 여러 번 해도 된다.
-- 상담 서버는 회원의 토큰으로만 읽고 쓴다. 관리자 열쇠를 쓰지 않으므로 아래 규칙이 유일한 울타리다.

create table if not exists public.profiles (
  user_id uuid primary key default auth.uid() references auth.users (id) on delete cascade,
  risk_type text not null check (risk_type in ('안정형', '안정추구형', '위험중립형', '적극투자형', '공격투자형')),
  diagnosed_on date not null
);

create table if not exists public.talks (
  chat_id uuid primary key,
  user_id uuid not null default auth.uid() references auth.users (id) on delete cascade,
  created_at timestamptz not null default now(),
  title text check (length(title) <= 1000),                         -- 고객의 첫말. 아직 말하지 않았으면 없다
  state jsonb not null check (length(state::text) <= 1000000),      -- 상담을 이어 가는 데 필요한 모든 것
  busy_until timestamptz,                                           -- 답을 만드는 동안의 때. 서버가 멈춰도 이때가 지나면 풀린다
  pending text check (length(pending) <= 1000)                      -- 답을 만드는 동안 고객이 방금 한 말
);

create index if not exists talks_latest on public.talks (user_id, created_at desc);

-- 내 줄만: 로그인한 회원은 자기 줄만 읽고, 넣고, 고치고, 지운다. 로그인하지 않은 사람은 아무것도 못 한다.
alter table public.profiles enable row level security;
alter table public.talks enable row level security;
revoke all on table public.profiles from public, anon, authenticated;
revoke all on table public.talks from public, anon, authenticated;
grant select, insert, update, delete on table public.profiles to authenticated;
grant select, insert, update, delete on table public.talks to authenticated;

drop policy if exists "내 투자성향만" on public.profiles;
create policy "내 투자성향만" on public.profiles for all to authenticated
  using ((select auth.uid()) = user_id) with check ((select auth.uid()) = user_id);
drop policy if exists "내 상담만" on public.talks;
create policy "내 상담만" on public.talks for all to authenticated
  using ((select auth.uid()) = user_id) with check ((select auth.uid()) = user_id);

-- 이용 횟수: 모델이 도는 컴퓨터가 하나라 한 사람이 하루 30번, 모두 합쳐 하루 300번까지만 말할 수 있다. 회원은 표를 읽지도 고치지도 못하고, 함수를 불러 하나 늘리기만 한다.
create table if not exists public.uses (
  user_id uuid not null references auth.users (id) on delete cascade,
  day date not null,
  count int not null,
  primary key (user_id, day)
);
create table if not exists public.uses_all (day date primary key, count int not null);   -- 모두의 합. 탈퇴했다가 다시 들어와도 줄지 않는다
alter table public.uses enable row level security;
alter table public.uses_all enable row level security;
revoke all on table public.uses from public, anon, authenticated;
revoke all on table public.uses_all from public, anon, authenticated;

create or replace function public.count_use() returns boolean
  language plpgsql security definer set search_path = '' as $$
declare
  me uuid := (select auth.uid());
  today date := (now() at time zone 'Asia/Seoul')::date;
begin
  delete from public.uses where day < today;   -- 지난 날의 횟수는 남기지 않는다
  delete from public.uses_all where day < today;
  if (select u.count from public.uses_all u where u.day = today) >= 300 then
    return false;
  end if;
  insert into public.uses as u values (me, today, 1) on conflict (user_id, day) do update set count = u.count + 1 where u.count < 30;
  if not found then
    return false;
  end if;
  insert into public.uses_all as u values (today, 1) on conflict (day) do update set count = u.count + 1;
  return true;
end;
$$;
revoke all on function public.count_use() from public, anon;
grant execute on function public.count_use() to authenticated;

-- 탈퇴: 부른 사람의 로그인 기록을 지운다. 위의 두 표는 따라 지워진다.
create or replace function public.delete_me() returns void
  language sql security definer set search_path = '' as $$
  delete from auth.users where id = (select auth.uid());
$$;
revoke all on function public.delete_me() from public, anon;
grant execute on function public.delete_me() to authenticated;
