use pairax_bpe::{CacheStatus,PairaxTokenizer as Tokenizer};
use std::{env,io::{self,BufRead,Write,Read},path::Path,time::Instant};

fn run() -> Result<(),String> {
    let a:Vec<_>=env::args().skip(1).collect();
    if matches!(a.first().map(String::as_str), Some("--help"|"-h")|None) {
        println!("pairax prepare MODEL CACHE\npairax encode MODEL [TEXT]\npairax cached MODEL CACHE [TEXT]\npairax mapped CACHE [TEXT]\npairax stream MODEL CACHE\npairax bench MODEL CACHE [TEXT]\nOmit TEXT to read UTF-8 stdin. Use trusted local files only.");
        return Ok(());
    }
    let t=Instant::now();
    let (tok,at)=match a[0].as_str(){
        "stream"|"prepare"|"cached"|"bench" if a.len()==3 || (a.len()==4 && !matches!(a[0].as_str(),"prepare"|"stream"))=>{
            if !a[2].ends_with(".pairax"){return Err("use a dedicated .pairax cache file".into())}
            if Path::new(&a[2]).exists(){
                let mut header=[0;8];
                {let mut file=std::fs::File::open(&a[2]).map_err(|e|e.to_string())?;
                    if file.read_exact(&mut header).is_err() || header!=pairax_bpe::cache::CACHE_MAGIC{
                        return Err("refusing to overwrite an unrelated file".into())
                    }
                }
            }
            let (m,status)=Tokenizer::open_report(&a[1],&a[2])?;
            eprintln!("{status:?}  {:.3} ms",t.elapsed().as_secs_f64()*1e3);
            if a[0]=="prepare"{
                if matches!(status,CacheStatus::MemoryOnly{..}){return Err("cache not saved".into())}
                println!("{} entries",m.vocab_size());
                return Ok(())
            }
            (m,3)
        },
        "encode" if (2..=3).contains(&a.len())=>(Tokenizer::try_load(&a[1])?,2),
        "mapped" if (2..=3).contains(&a.len())=>(Tokenizer::try_load_cache(&a[1])?,2),
        _=>return Err("invalid arguments; see pairax --help".into())
    };
    if tok.requires_nfc(){eprintln!("input must already be NFC normalized")}
    if a[0]=="stream"{
        let mut scratch=tok.new_scratch();
        let mut out=io::stdout().lock();
        let mut ids=Vec::new();
        for line in io::stdin().lock().lines(){
            let line=line.map_err(|e|e.to_string())?;
            tok.encode_reset(line.as_bytes(),&mut ids,&mut scratch);
            writeln!(out,"{ids:?}").and_then(|_|out.flush()).map_err(|e|e.to_string())?;
        }
        return Ok(())
    }
    let mut text=String::new();
    if let Some(x)=a.get(at){text=x.clone()}else{io::stdin().read_to_string(&mut text).map_err(|e|e.to_string())?;}
    let mut scr=tok.new_scratch();
    let mut ids=Vec::new();
    let start=Instant::now();
    tok.encode_reset(text.as_bytes(),&mut ids,&mut scr);
    let first=start.elapsed();
    if a[0]=="bench"{
        let mut times=[0u128;31];
        let mut next=Vec::with_capacity(ids.len());
        for n in &mut times{
            let clock=Instant::now();
            tok.encode_reset(text.as_bytes(),&mut next,&mut scr);
            *n=clock.elapsed().as_nanos();
            if next!=ids{return Err("unstable output".into())}
        }
        times.sort_unstable();
        println!("bytes={} ids={} first_ns={} median_reset_ns={} runs=31",text.len(),ids.len(),first.as_nanos(),times[15]);
    }else{println!("{ids:?}")}
    Ok(())
}
fn main(){if let Err(e)=run(){eprintln!("{e}");std::process::exit(1)}}
