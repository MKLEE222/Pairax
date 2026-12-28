use std::{env,fs,time::Instant,ffi::{CString,c_void}};
use pairax_bpe::PairaxTokenizer;
use pairax_bpe::DocumentCache;
#[repr(C)]
struct Options { size:u32,tier:u32,flags:u32,reserved:u32,diag:*mut c_void }
extern "C" {
 fn toks_version()->*const i8;
 fn toks_load(ctx:*mut *mut c_void,path:*const i8,opts:*const Options)->i64;
 fn toks_scratch_bytes(ctx:*const c_void,len:u64,flags:u32)->u64;
 fn toks_scratch_init(ctx:*const c_void,p:*mut u8,len:u64,flags:u32)->i64;
 fn toks_encode(ctx:*const c_void,text:*const u8,len:u64,flags:u32,out:*mut u32,cap:u64,scr:*mut u8)->i64;
 fn toks_unload(ctx:*mut c_void);
}
fn main(){
 let args:Vec<_>=env::args().collect();
 let dir=std::path::Path::new(&args[1]);
 let docs:Vec<_>=fs::read_to_string(dir.join("cd1.tsv")).unwrap().lines().skip(1)
 .map(|line|fs::read_to_string(dir.join("cd1").join(line.split('\t').nth(1).unwrap())).unwrap()).collect();
 let model=&args[2];
 let cl=args[3]=="cl100k";
 let path=CString::new(model.as_str()).unwrap();
 tiktoken::set_parallelism(1);
 let tt=if cl{tiktoken::encoding::cl100k_base()}else{tiktoken::encoding::o200k_base()};
 let px=PairaxTokenizer::load(model);
 let mut delayed=DocumentCache::deferred(&px,4<<20);
 let mut aa=px.new_scratch();
 let mut cache=DocumentCache::new(&px, 4<<20);
 let mut s=px.new_scratch();
 let mut ctx=std::ptr::null_mut();
 let opts=Options{size:size_of::<Options>() as u32,tier:if args.get(5).is_some_and(|x|x=="avx2"){3}else{0},flags:0,reserved:0,diag:std::ptr::null_mut()};
 unsafe {
 let version=std::ffi::CStr::from_ptr(toks_version()).to_str().unwrap();
 eprintln!("toks {version}");
 assert_eq!(version,"0.3.4");
 assert_eq!(toks_load(&mut ctx,path.as_ptr(),&opts),0);
 let flags=if args.get(4).is_some_and(|v|v=="nomemo"){1<<20}else{0};
 let reset=args.get(4).is_some_and(|v|v=="reset");
 let len=toks_scratch_bytes(ctx,docs.iter().map(|x|x.len()).max().unwrap() as u64+4,flags);
 let mut buf=vec![0u8;len as usize];
 assert_eq!(toks_scratch_init(ctx,buf.as_mut_ptr(),len,flags),0);
 let mut out=Vec::with_capacity(100000);
 let mut gold:Vec<_>=docs.iter().map(|x|{let mut v=vec![];tt.encode_into(x,&mut v);v}).collect();
 println!("model,round,arm,doc,ns,ids,hits,admissions,payload");
 let mode=&args[4];
 let mut logs=String::new();
 let mut seed=if args.get(5).is_some_and(|x|x=="avx2"){7919u64}else{137u64};
 let mut order:Vec<_>=(0..docs.len()).collect();
 for r in 0..=51 {
 let mut batch=docs.clone();
 for (i,x) in batch.iter_mut().enumerate(){
 if mode=="scatter" || mode=="miss" || (mode=="mixed" && i%2==0) {
 let offset=x.char_indices().nth(if mode=="scatter"{(i*137+r*53)%3000}else{128}).unwrap().0;
 x.insert_str(offset,&format!("{r:04}"));
 }
 }
 if mode!="warm" {for (x,y) in batch.iter().zip(gold.iter_mut()) {y.clear();tt.encode_into(x,y);}}
 for i in (1..order.len()).rev(){
 seed=seed.wrapping_mul(6364136223846793005).wrapping_add(1);
 order.swap(i,(seed>>32) as usize%(i+1));
 }
 let copies=[batch.clone(),batch.clone(),batch.clone(),batch.clone(),batch.clone()];
 for j in 0..5 {
 let arm=([0,1,4,2,3][if (r/5)%2==0{j}else{4-j}]+r)%5;
 for k in 0..docs.len(){
 let i=order[k];
 let x=&copies[arm][i];
 out.clear();
 let start=Instant::now();
 match arm {
 0 if reset=>{px.encode_reset(x.as_bytes(),&mut out,&mut s);},
 0=>{px.encode_warm(x.as_bytes(),&mut out,&mut s);},
 3=>{delayed.encode(x.as_bytes(),&mut out);},
 4=>{px.encode_warm(x.as_bytes(),&mut out,&mut aa);},
 1=>{cache.encode(x.as_bytes(),&mut out);},
 _=>{if reset{assert_eq!(toks_scratch_init(ctx,buf.as_mut_ptr(),len,flags),0);}let n=toks_encode(ctx,x.as_ptr(),x.len() as u64,54,out.as_mut_ptr(),out.capacity() as u64,buf.as_mut_ptr());
 assert!(n>=0 && n as usize<=out.capacity());out.set_len(n as usize);}
 }
 let elapsed=start.elapsed().as_nanos();
 std::hint::black_box(&out);
 assert!(out==gold[i],"mismatch {arm} {i}");
 let c=if arm==1{&cache}else{&delayed};
 let stats=if arm==1||arm==3{(c.hits(),c.admissions(),c.payload_bytes())}else{(0,0,0)};
 logs.push_str(&format!("{},{r},{},{i},{elapsed},{},{},{},{}\n",args[3],["pairax","cached","toks","deferred","aa"][arm],out.len(),stats.0,stats.1,stats.2));
 }
 }
 }
 print!("{logs}");
 eprintln!("{} {} hits={} bytes={}",args[3],mode,cache.hits(),cache.payload_bytes());
 cache.clear();
 toks_unload(ctx);
 }
}



