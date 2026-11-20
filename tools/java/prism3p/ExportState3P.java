// SPDX-License-Identifier: GPL-3.0-only
package com.epsilon.prism.model;

import ai.djl.Device;
import ai.djl.ndarray.NDManager;
import com.epsilon.agent.runtime.Precision;
import java.nio.file.*;
import java.util.*;

/** Stage 2 reference. Separate output directory leaves the stage 1 corpus intact. */
public final class ExportState3P {
  public static void main(String[] args) throws Exception {
    if(args.length!=2)throw new IllegalArgumentException("ExportState3P MODEL_M0 OUT_DIR");
    Path model=Path.of(args[0]),out=Path.of(args[1]);Files.createDirectories(out);
    var schema=Export3P.schema();
    if(!Export3P.sha(model.resolve("weights.bin")).equals(Export3P.WEIGHTS) ||
        !schema.get("inputSchema").equals("f22b982987b2d084") || !schema.get("headSchema").equals("396d676ebb8abdb3"))
      throw new IllegalStateException("wrong pinned 3P weights/schema");
    Files.writeString(out.resolve("schema.json"),Export3P.JSON.toJson(schema));
    var decisions=ConstructedState3P.corpus();
    StateCoverage3P.verify(decisions);
    try(FrozenNetwork network=FrozenNetwork.load(model,Device.cpu(),Precision.FLOAT32);
        NDManager owner=NDManager.newBaseManager(Device.cpu(),"PyTorch")) {
      PrismNetwork bf16=PrismNetwork.load(model,owner);
      Export3P.dump(out.resolve("empty-state.npz"),decisions.subList(0,1),network,bf16,true);
      // Bound reference attention/scorer memory independently of corpus growth.
      for(int first=0;first<decisions.size();first+=8)
        Export3P.dump(out.resolve(String.format("state-%02d.npz",first/8)),decisions.subList(first,Math.min(first+8,decisions.size())),network,bf16,true);
    }
    Files.writeString(out.resolve("endings.json"),Export3P.JSON.toJson(ConstructedState3P.ENDINGS));
    Map<String,String> hashes=new TreeMap<>(),sources=new TreeMap<>();
    try(var files=Files.list(out)) {
      for(Path file:files.filter(p -> p.getFileName().toString().endsWith(".npz") || p.getFileName().toString().equals("endings.json")).toList())
        hashes.put(file.getFileName().toString(),Export3P.sha(file));
    }
    try(var files=Files.list(Path.of("tools/java/prism3p"))) {
      for(Path file:files.filter(p -> p.toString().endsWith(".java")).toList())sources.put(file.toString(),Export3P.sha(file));
    }
    Files.writeString(out.resolve("corpus.json"),Export3P.JSON.toJson(Map.of("commit",Export3P.COMMIT,
        "state_schema",2,"decisions",decisions.size(),"files",hashes,"helper_sources",sources)));
    System.out.println("Stage 2 exported "+decisions.size()+" constructed decisions");
  }
}
