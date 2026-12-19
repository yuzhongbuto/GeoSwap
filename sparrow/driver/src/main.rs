// Timing / input adapter only. optimize(), LBF, the separator, and the search are upstream.
use anyhow::{Result,ensure};
use jagua_rs::Instant;
use jagua_rs::io::import::Importer;
use jagua_rs::probs::spp::entities::SPSolution;
use jagua_rs::probs::spp::io::{export,import_instance,ext_repr::ExtSPInstance};
use rand::{SeedableRng,rngs::Xoshiro256PlusPlus};
use serde_json::{Value,json};
use sparrow::config::DEFAULT_SPARROW_CONFIG;
use sparrow::consts::{DEFAULT_EXPLORE_TIME_RATIO,DEFAULT_COMPRESS_TIME_RATIO};
use sparrow::optimizer::optimize;
use sparrow::util::listener::{SolutionListener,ReportType,OptimizationPhase};
use sparrow::util::terminator::BasicTerminator;
use std::time::Duration;
use std::{env,fs};
use std::io::{BufWriter,Write};

#[link(name="kernel32")]
unsafe extern "system" { fn QueryPerformanceCounter(n:*mut i64) -> i32; }
fn stamp()->i64{
    let mut ticks=0;
    assert_ne!(unsafe{QueryPerformanceCounter(&mut ticks)},0);
    ticks
}
struct Log{
    epoch:Instant,
    t0:i64,
    compression:i64,
    events:Vec<Value>,
}
impl SolutionListener for Log{
    fn report_phase(&mut self,phase:OptimizationPhase){
        let t=stamp();
        match phase {
            OptimizationPhase::Exploration=>self.t0=t,
            OptimizationPhase::Compression=>self.compression=t,
        }
    }
    fn report(&mut self,r:ReportType,s:&SPSolution){
        if !matches!(r,ReportType::ExplFeas|ReportType::CmprFeas|ReportType::Final){return;}
        let t=stamp();
        let x=export(s,self.epoch);
        let a=x.layout.placed_items.iter().map(|it|{
            let q=&it.transformation;
            json!([it.item_id, f64::from(q.rotation), f64::from(q.translation.0),
                   f64::from(q.translation.1),q.reflected])
        }).collect::<Vec<_>>();
        self.events.push(json!([t,format!("{:?}",r),f64::from(x.strip_width),a]));
    }
}
fn main()->Result<()>{
    let args:Vec<String>=env::args().collect();
    let seed=args[2].parse::<u64>()?;
    let budget=Duration::from_secs_f64(args[3].parse()?);
    let mut log=Log{epoch:Instant::now(),t0:0,compression:0,events:Vec::new()};
    let read_at=stamp();
    let mut src:Value=serde_json::from_slice(&fs::read(&args[1])?)?;
    let h=src["strip_height"].as_f64().unwrap();
    let scale=2.0_f64.powf((1000.0/h).log2().round_ties_even());
    src["strip_height"]=json!(h*scale);
    src["min_item_separation"]=json!(0.);
    for item in src["items"].as_array_mut().unwrap(){
        let angles=item.as_object_mut().unwrap().remove("allowed_orientations").unwrap();
        item["orientation"]=json!({"rotation":{"mode":"discrete","angles":angles}});
        ensure!(item["shape"]["type"]=="simple_polygon");
        for xy in item["shape"]["data"].as_array_mut().unwrap(){
            for v in xy.as_array_mut().unwrap(){*v=json!(v.as_f64().unwrap()*scale);}
        }
    }
    let ext:ExtSPInstance=serde_json::from_value(src)?;
    let mut cfg=DEFAULT_SPARROW_CONFIG;
    cfg.rng_seed=Some(seed as usize);
    cfg.expl_cfg.time_limit=budget.mul_f32(DEFAULT_EXPLORE_TIME_RATIO);
    cfg.cmpr_cfg.time_limit=budget.mul_f32(DEFAULT_COMPRESS_TIME_RATIO);
    cfg.expl_cfg.separator_config.n_workers=1;
    cfg.cmpr_cfg.separator_config.n_workers=1;
    cfg.poly_simpl_tolerance=None;
    cfg.narrow_concavity_cutoff_ratio=None;
    let imp=Importer::new(cfg.cde_config,cfg.poly_simpl_tolerance,cfg.narrow_concavity_cutoff_ratio);
    let inst=import_instance(&imp,&ext)?;
    let qty=inst.total_item_qty();
    let prepared=stamp();
    let mut term=BasicTerminator::new();
    let sol=optimize(inst,Xoshiro256PlusPlus::seed_from_u64(seed),&mut log,
                    &mut term,&cfg.expl_cfg,&cfg.cmpr_cfg,None)?;
    let finish=stamp();
    ensure!(log.t0>0 && log.compression>0 && !log.events.is_empty());
    let mut out=BufWriter::new(fs::File::create(&args[4])?);
    serde_json::to_writer(&mut out,&json!({"case":ext.name,"seed":seed,"n":qty,
       "scale":scale,"height":ext.strip_height,"read_at":read_at,"prepared":prepared,
       "t0":log.t0,"compression":log.compression,"finish":finish,
       "last":f64::from(sol.strip_width()),"events":log.events}))?;
    out.flush()?;
    Ok(())
}
