// SPDX-License-Identifier: GPL-3.0-only
package com.epsilon.prism.model;

import ai.djl.Device;
import ai.djl.ndarray.NDManager;
import com.epsilon.agent.runtime.Precision;
import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import java.nio.file.*;
import java.util.*;

/** Export every successful recipe, persist all failures, then return a failure exit code. */
public final class ExportState3P {
  static final Gson DIAGNOSTICS=new GsonBuilder().setPrettyPrinting().serializeNulls().create();
  public static void main(String[] args) throws Exception {
    if(args.length!=2)throw new IllegalArgumentException("ExportState3P MODEL_M0 OUT_DIR");
    Path model=Path.of(args[0]),out=Path.of(args[1]);Files.createDirectories(out);
    var schema=Export3P.schema();
    if(!Export3P.sha(model.resolve("weights.bin")).equals(Export3P.WEIGHTS) ||
        !schema.get("inputSchema").equals("f22b982987b2d084") || !schema.get("headSchema").equals("396d676ebb8abdb3"))
      throw new IllegalStateException("wrong pinned 3P weights/schema");
    Files.writeString(out.resolve("schema.json"),Export3P.JSON.toJson(schema));
    Corpus3P corpus=ConstructedState3P.corpus();
    List<String> globals=new ArrayList<>();List<String> outputs=new ArrayList<>();
    // The manifest is replaced even if no scene survives. Never scan stale NPZs.
    writeReceipt(out,corpus,outputs,globals,false);
    if(!corpus.decisions().isEmpty()) {
      try(FrozenNetwork network=FrozenNetwork.load(model,Device.cpu(),Precision.FLOAT32);
          NDManager owner=NDManager.newBaseManager(Device.cpu(),"PyTorch")) {
        PrismNetwork bf16=PrismNetwork.load(model,owner);
        for(int i=0;i<corpus.cases.size();i++) {
          Corpus3P.Case c=corpus.cases.get(i);
          if(!c.passed)continue;
          List<String> files=new ArrayList<>();
          try {
            for(int first=0;first<c.rows.size();first+=8) {
              String file=String.format("state-%02d-%02d.npz",i,first/8);
              Export3P.dump(out.resolve(file),c.rows.subList(first,Math.min(first+8,c.rows.size())),network,bf16,true);
              files.add(file);
            }
            outputs.addAll(files);c.report.put("files",files);c.report.put("exported_rows",c.rows.size());
            c.report.put("phase","exported");
          } catch(Exception error) {c.fail("export",error);}
          writeReceipt(out,corpus,outputs,globals,false);
        }
        var empty=corpus.decisions().stream().filter(d -> d.observation().publicEvents()==0).findFirst();
        if(empty.isPresent()) {
          try {
            Export3P.dump(out.resolve("empty-state.npz"),List.of(empty.get()),network,bf16,true);
            outputs.add("empty-state.npz");
          } catch(Exception error) {globals.add("empty-event batch: "+error);}
        } else globals.add("no successful empty-event decision");
      } catch(Exception error) {globals.add("reference network: "+error);}
    }
    for(Corpus3P.Case c:corpus.cases)if(c.passed&&!c.report.containsKey("files"))
      c.fail("export",new IllegalStateException("reference export did not reach this scene: "+globals));
    boolean complete=corpus.complete()&&globals.isEmpty()&&corpus.decisions().size()==63&&
        corpus.cases.size()==40&&corpus.cases.stream().flatMap(c -> c.endings.stream()).count()==21&&
        StateCoverage3P.complete(corpus.decisions());
    writeReceipt(out,corpus,outputs,globals,complete);
    corpus.summary();
    for(String error:globals)System.err.println(error);
    System.out.println("Corpus "+(complete?"COMPLETE":"PARTIAL")+"; diagnostics: "+out.resolve("scenes.json"));
    if(!complete)System.exit(1);
  }

  static void writeReceipt(Path out,Corpus3P corpus,List<String> outputs,List<String> globals,boolean complete) throws Exception {
    var reports=corpus.cases.stream().map(c -> c.report).toList();
    var endings=corpus.cases.stream().filter(c -> c.passed&&c.report.containsKey("files")).flatMap(c -> c.endings.stream()).toList();
    Files.writeString(out.resolve("scenes.json"),DIAGNOSTICS.toJson(reports));
    Files.writeString(out.resolve("endings.json"),Export3P.JSON.toJson(endings));
    Map<String,String> hashes=new TreeMap<>(),sources=new TreeMap<>();
    for(String file:outputs)hashes.put(file,Export3P.sha(out.resolve(file)));
    for(String file:List.of("scenes.json","endings.json"))hashes.put(file,Export3P.sha(out.resolve(file)));
    try(var files=Files.list(Path.of("tools/java/prism3p"))) {
      for(Path file:files.filter(p -> p.toString().endsWith(".java")).toList())sources.put(file.toString(),Export3P.sha(file));
    }
    Map<String,Object> manifest=new LinkedHashMap<>();
    manifest.put("commit",Export3P.COMMIT);manifest.put("state_schema",2);manifest.put("corpus_format",2);
    manifest.put("complete",complete);manifest.put("expected_decisions",63);manifest.put("expected_scenes",40);manifest.put("expected_endings",21);
    manifest.put("decisions",corpus.cases.stream().mapToInt(c -> c.passed&&c.report.containsKey("files")?c.rows.size():0).sum());
    manifest.put("scene_results",reports);manifest.put("global_errors",globals);manifest.put("files",hashes);manifest.put("helper_sources",sources);
    Files.writeString(out.resolve("corpus.json"),DIAGNOSTICS.toJson(manifest));
  }
}
