import assert from 'node:assert/strict';
import test from 'node:test';
import { cut, find } from '../src/pages/funds.js';

const fund = (company, name) => ({ company, name, kind: '주식형', grade: 2 });
const FUNDS = [fund('나운용', '미국 배당 1호'), fund('가운용', 'ABC 반도체'), fund('나운용', '국공채'), fund('다운용', '유럽 배당')];
const names = groups => groups.map(g => [g.company, ...g.funds.map(f => f.name)]);

test('찾는 말이 없으면 모두, 펀드가 많은 운용사부터 보여 준다', () => {
  assert.deepEqual(names(find(FUNDS, '')), [['나운용', '국공채', '미국 배당 1호'], ['가운용', 'ABC 반도체'], ['다운용', '유럽 배당']]);
});
test('펀드 이름의 일부로 찾는다. 대소문자와 띄어쓰기는 달라도 된다', () => {
  assert.deepEqual(names(find(FUNDS, 'abc')), [['가운용', 'ABC 반도체']]);
  assert.deepEqual(names(find(FUNDS, '미국배당')), [['나운용', '미국 배당 1호']]);
  assert.deepEqual(names(find(FUNDS, '  배당  미국 ')), [['나운용', '미국 배당 1호']]);   // 낱말의 차례가 바뀌어도 된다
});
test('운용사 이름으로 찾으면 그 회사의 펀드가 모두 나온다', () => {
  assert.deepEqual(names(find(FUNDS, '나운용')), [['나운용', '국공채', '미국 배당 1호']]);
  assert.deepEqual(names(find(FUNDS, '나운용 배당')), [['나운용', '미국 배당 1호']]);
});
test('쉼표로 나눠 적거나 풀어 쓴 한글(맥의 파일 이름)을 붙여도 찾는다', () => {
  assert.deepEqual(names(find(FUNDS, '나운용, 배당')), [['나운용', '미국 배당 1호']]);
  assert.deepEqual(names(find(FUNDS, '유럽'.normalize('NFD'))), [['다운용', '유럽 배당']]);
});
test('회사 이름의 끝과 펀드 이름의 앞을 이어서 찾지 않는다', () => assert.deepEqual(find(FUNDS, '용국공'), []));
test('없으면 빈 목록이다', () => assert.deepEqual(find(FUNDS, '금'), []));
test('운용사가 비어 있으면 따로 묶는다', () => assert.deepEqual(names(find([fund('', '가')], '')), [['운용사 정보 없음', '가']]));
test('찾은 말이 있는 자리를 나눈다', () => {
  assert.deepEqual(cut('ABC 미국 배당', 'abc 배당'), [['ABC', true], [' 미국 ', false], ['배당', true]]);
  assert.deepEqual(cut('국공채(1호)', '(1'), [['국공채', false], ['(1', true], ['호)', false]]);   // 괄호도 글자로 찾는다
  assert.deepEqual(cut('국공채', ''), [['국공채', false]]);
  assert.deepEqual(cut('AB CD 1호', 'abcd'), [['AB CD', true], [' 1호', false]]);   // 띄어쓰기가 달라도 찾으므로 표시도 한다
  assert.deepEqual(cut('고배당주', '배당 배당주'), [['고', false], ['배당주', true]]);   // 겹치면 긴 것
});
