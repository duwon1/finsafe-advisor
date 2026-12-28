/** 참인 이름만 이어 class로 쓴다. */
export const cx = (...names) => names.filter(Boolean).join(' ') || undefined;
