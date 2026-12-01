#![allow(dead_code)]
//! Test-only access to the CADET fixtures (src/fixtures) and a minimal JSON reader.

pub fn f32s(b: &[u8]) -> Vec<f64> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64).collect()
}

#[derive(Debug, Clone)]
pub enum J {
    Num(f64),
    Str(String),
    Arr(Vec<J>),
    Obj(Vec<(String, J)>),
    Other,
}

impl J {
    pub fn get(&self, k: &str) -> &J {
        match self {
            J::Obj(v) => &v.iter().find(|(a, _)| a == k).unwrap_or_else(|| panic!("no key {k}")).1,
            _ => panic!("not an object"),
        }
    }
    pub fn at(&self, i: usize) -> &J {
        match self {
            J::Arr(v) => &v[i],
            _ => panic!("not an array"),
        }
    }
    pub fn f(&self) -> f64 {
        match self {
            J::Num(x) => *x,
            _ => panic!("not a number: {self:?}"),
        }
    }
}

pub fn parse(s: &str) -> J {
    let b = s.as_bytes();
    let mut i = 0;
    let v = value(b, &mut i);
    v
}

fn ws(b: &[u8], i: &mut usize) {
    while *i < b.len() && (b[*i] as char).is_whitespace() {
        *i += 1;
    }
}

fn value(b: &[u8], i: &mut usize) -> J {
    ws(b, i);
    match b[*i] {
        b'{' => {
            *i += 1;
            let mut v = vec![];
            loop {
                ws(b, i);
                if b[*i] == b'}' {
                    *i += 1;
                    break;
                }
                let k = match value(b, i) {
                    J::Str(s) => s,
                    _ => panic!("key"),
                };
                ws(b, i);
                *i += 1; // :
                let x = value(b, i);
                v.push((k, x));
                ws(b, i);
                if b[*i] == b',' {
                    *i += 1;
                }
            }
            J::Obj(v)
        }
        b'[' => {
            *i += 1;
            let mut v = vec![];
            loop {
                ws(b, i);
                if b[*i] == b']' {
                    *i += 1;
                    break;
                }
                v.push(value(b, i));
                ws(b, i);
                if b[*i] == b',' {
                    *i += 1;
                }
            }
            J::Arr(v)
        }
        b'"' => {
            *i += 1;
            let s0 = *i;
            while b[*i] != b'"' {
                if b[*i] == b'\\' {
                    *i += 1;
                }
                *i += 1;
            }
            let s = String::from_utf8_lossy(&b[s0..*i]).to_string();
            *i += 1;
            J::Str(s)
        }
        b't' | b'f' | b'n' => {
            while *i < b.len() && (b[*i] as char).is_ascii_alphabetic() {
                *i += 1;
            }
            J::Other
        }
        _ => {
            let s0 = *i;
            while *i < b.len() && matches!(b[*i], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E') {
                *i += 1;
            }
            J::Num(std::str::from_utf8(&b[s0..*i]).unwrap().parse().unwrap())
        }
    }
}

pub fn targets() -> J {
    parse(include_str!("fixtures/targets.json"))
}
