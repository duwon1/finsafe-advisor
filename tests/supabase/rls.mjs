// 데이터베이스의 "내 줄만" 규칙(supabase/schema.sql)을 진짜 PostgreSQL에서 시험한다. node rls.mjs <PGlite가 있는 폴더> [--no-rules]
// Supabase가 미리 만들어 두는 것(역할, auth.users, auth.uid)은 여기서 흉내 낸다. 예전 프로젝트처럼 표의 권한을 모두에게 주는 가장 나쁜 설정에서 시작한다.
import fs from 'node:fs'; import path from 'node:path'; import { pathToFileURL } from 'node:url';
const [, , home, flag] = process.argv, { PGlite } = await import(pathToFileURL(path.join(home, 'node_modules/@electric-sql/pglite/dist/index.js')));
const db = new PGlite(), A = '11111111-1111-4111-8111-111111111111', B = '22222222-2222-4222-8222-222222222222', TALK = 'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa', OTHER = 'bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb';
await db.exec(`create role anon nologin; create role authenticated nologin; create schema auth; grant usage on schema public, auth to anon, authenticated;
  create table auth.users (id uuid primary key, email text);
  create function auth.uid() returns uuid language sql stable as $$ select (nullif(current_setting('request.jwt.claims', true), '')::jsonb ->> 'sub')::uuid $$;
  alter default privileges in schema public grant all on tables to anon, authenticated; insert into auth.users values ('${A}', 'a@example.com'), ('${B}', 'b@example.com');`);
let sql = fs.readFileSync(new URL('../../supabase/schema.sql', import.meta.url), 'utf8');
if (flag === '--no-rules') sql = sql.replace(/alter table .* enable row level security;/g, '').replace(/revoke all on table .*;/g, '');   // 규칙이 없으면 시험이 실패하는지 본다
await db.exec(sql); await db.exec(sql);   // 두 번 붙여 넣어도 된다

let bad = 0; const check = (name, ok, more = '') => { if (!ok) bad++; console.log(ok ? '통과' : '실패', name, ok ? '' : more); };
// 한 사람으로서 한 문장을 돌린다. 오류면 코드를 돌려준다
async function as(who, text, params = []) {
  try {
    return await db.transaction(async t => { await t.query(`select set_config('request.jwt.claims', $1, true)`, [who ? JSON.stringify({ sub: who, role: 'authenticated' }) : '']); await t.exec(`set local role ${who ? 'authenticated' : 'anon'}`); const r = await t.query(text, params); return { rows: r.rows, n: r.affectedRows }; });
  } catch (e) { return { error: e.code, words: e.message + ' ' + (e.detail ?? '') }; }
}
const add = (who, chat, words) => as(who, `insert into talks (chat_id, title, state) values ($1, $2, $3)`, [chat, words, JSON.stringify({ secret: words })]);
check('회원은 자기 상담을 넣는다', !(await add(A, TALK, 'A의 말')).error); check('다른 회원도 자기 상담을 넣는다', !(await add(B, OTHER, 'B의 말')).error);
check('회원은 자기 투자성향을 넣고 고친다', !(await as(A, `insert into profiles (risk_type, diagnosed_on) values ('안정형', current_date) on conflict (user_id) do update set risk_type = excluded.risk_type`)).error
  && !(await as(A, `insert into profiles (risk_type, diagnosed_on) values ('위험중립형', current_date) on conflict (user_id) do update set risk_type = excluded.risk_type`)).error && (await as(A, 'select risk_type from profiles')).rows[0]?.risk_type === '위험중립형');
await as(B, `insert into profiles (risk_type, diagnosed_on) values ('공격투자형', current_date)`);
for (const [table, key] of [['talks', 'chat_id'], ['profiles', 'user_id']]) {
  const mine = await as(A, `select user_id from ${table}`), id = table === 'talks' ? OTHER : B;
  check(`${table}: 자기 줄만 보인다`, mine.rows?.length === 1 && mine.rows[0].user_id === A, JSON.stringify(mine));
  check(`${table}: 번호를 알아도 남의 줄은 보이지 않는다`, (await as(A, `select * from ${table} where ${key} = $1`, [id])).rows?.length === 0);
  const change = await as(A, table === 'talks' ? `update talks set title = '바꿈' where ${key} = $1` : `update profiles set risk_type = '안정형' where ${key} = $1`, [id]); check(`${table}: 남의 줄은 고쳐지지 않는다`, change.n === 0, JSON.stringify(change));
  const wipe = await as(A, `delete from ${table} where ${key} = $1`, [id]); check(`${table}: 남의 줄은 지워지지 않는다`, wipe.n === 0, JSON.stringify(wipe));
  const give = await as(A, `update ${table} set user_id = $1 where user_id = $2`, [B, A]); check(`${table}: 자기 줄을 남에게 넘기지 못한다`, !!give.error, JSON.stringify(give));
  for (const [what, text] of [['읽기', `select * from ${table}`], ['지우기', `delete from ${table}`]]) { const r = await as(null, text); check(`${table}: 로그인하지 않으면 ${what} 안 됨`, !!r.error || (r.rows?.length === 0 && !r.n), JSON.stringify(r)); }
}
const SPARE = 'dddddddd-dddd-4ddd-8ddd-dddddddddddd'; await add(A, SPARE, '지울 말'); const drop = await as(A, 'delete from talks where chat_id = $1 returning chat_id', [SPARE]);
check('회원은 자기 상담 하나만 골라 지운다', drop.rows?.length === 1 && (await as(A, 'select chat_id from talks')).rows?.map(r => r.chat_id).join() === TALK, JSON.stringify(drop));
const forge = await as(A, `insert into talks (chat_id, user_id, title, state) values (gen_random_uuid(), $1, 'x', '{}')`, [B]); check('남의 이름으로 상담을 넣지 못한다', !!forge.error, JSON.stringify(forge));
const clash = await add(A, OTHER, '덮어쓰기'); check('남의 상담 번호로 넣으면 오류이고 내용이 드러나지 않는다', clash.error === '23505' && !/B의 말/.test(clash.words), JSON.stringify(clash));
const nobody = await add(null, 'cccccccc-cccc-4ccc-8ccc-cccccccccccc', 'x'); check('로그인하지 않으면 넣지 못한다', !!nobody.error, JSON.stringify(nobody));
check('성향은 다섯 가지뿐이다', (await as(A, `update profiles set risk_type = '아무거나'`)).error === '23514');
check('너무 큰 상담은 넣지 못한다', (await as(A, `update talks set state = to_jsonb(repeat('가', 1000001))`)).error === '23514');
check('회원은 다른 회원의 로그인 기록을 읽지 못한다', !!(await as(A, 'select * from auth.users')).error);
// 이용 횟수: 회원은 함수로만 셀 수 있고, 표를 읽거나 고쳐서 횟수를 되돌릴 수 없다
const count = async who => { const r = await as(who, 'select count_use() ok'); return r.error ?? r.rows[0].ok; };
let used = []; for (let n = 0; n < 31; n++) used.push(await count(A)); check('하루 30번까지 되고 31번째는 안 된다', used.filter(x => x === true).length === 30 && used[30] === false, JSON.stringify(used));
check('다른 회원의 횟수는 따로 센다', (await count(B)) === true);
for (const table of ['uses', 'uses_all']) for (const text of [`select * from ${table}`, `update ${table} set count = 0`, `delete from ${table}`]) { const r = await as(A, text); check(`${table}: 회원은 ${text.split(' ')[0]} 할 수 없다`, r.error === '42501', JSON.stringify(r)); }
check('로그인하지 않으면 세지 못한다', !!(await as(null, 'select count_use()')).error);
await db.query('update uses_all set count = 300'); check('모두 합쳐 300번이면 남은 회원도 안 된다', (await count(B)) === false);
await db.query(`update uses set day = day - 1`); await db.query(`update uses_all set day = day - 1`); check('다음 날에는 다시 된다', (await count(A)) === true);
check('지난 날의 횟수는 지워진다', (await db.query('select (select count(*)::int from uses) a, (select count(*)::int from uses_all) b')).rows[0].a === 1);
check('로그인하지 않으면 탈퇴를 부르지 못한다', !!(await as(null, 'select delete_me()')).error);
check('탈퇴를 부른다', !(await as(A, 'select delete_me()')).error);
const left = (await db.query(`select (select array_agg(id::text) from auth.users) u, (select count(*)::int from talks where user_id = '${A}') t, (select count(*)::int from profiles where user_id = '${A}') p, (select count(*)::int from talks) all_t, (select count(*)::int from profiles) all_p`)).rows[0];
check('탈퇴한 사람만 모두 지워진다', JSON.stringify(left) === JSON.stringify({ u: [B], t: 0, p: 0, all_t: 1, all_p: 1 }), JSON.stringify(left));
await db.close(); console.log(bad ? `실패 ${bad}` : '모두 통과'); process.exit(bad ? 1 : 0);
