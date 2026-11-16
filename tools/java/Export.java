// Uses HostBatch.java, BatchIndex.java, RelationClass.java, FrozenNetwork.java,
// Prior.java and Greedy.java from KoutaChan/Epsilon commit 6a3698f.
// Modified 2026-11-16 by EpsilonJAX contributors for NPZ export. GPL-3.0-only.
package com.epsilon.prism.model;

import ai.djl.Device;
import ai.djl.ndarray.*;
import ai.djl.ndarray.types.*;
import ai.djl.training.ParameterStore;
import com.epsilon.client.riichi.MjaiRequest;
import com.epsilon.core.*;
import com.epsilon.engine.*;
import com.epsilon.engine.player.HeuristicPlayer;
import com.epsilon.prism.core.Greedy;
import com.epsilon.prism.input.*;
import com.epsilon.prism.input.InputSchema.*;
import com.epsilon.prism.observe.*;
import com.epsilon.prism.policy.*;
import com.google.gson.*;
import java.nio.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.io.*;
import java.util.*;
import java.util.zip.*;

/** CPU eager reference, compiled against the unmodified v760 release jar. */
public final class Export {
  record Decision(Observation observation, List<Action> legal, String origin) {}
  private static final ObservationWriter WRITER = new ObservationWriter();
  private static final ObservationArena ARENA = new ObservationArena(4096);
  private static boolean allDecisions;

  public static void main(String[] args) throws Exception {
    if (args.length == 1 && args[0].equals("--schema")) {
      System.out.println(new GsonBuilder().setPrettyPrinting().create().toJson(schema()));
      return;
    }
    if (args.length < 3) throw new IllegalArgumentException("Export MODEL REQUEST_JSON OUTPUT [ROUNDS=3] [EDGE_JSON]");
    Path output = Path.of(args[2]);
    Files.createDirectories(output);
    List<Decision> decisions = new ArrayList<>();
    JsonObject requests = JsonParser.parseString(Files.readString(Path.of(args[1]))).getAsJsonObject();
    for (var entry : requests.entrySet()) {
      MjaiRequest request = MjaiRequest.read(entry.getValue().getAsJsonObject());
      decisions.add(capture(request.observation(), EngineDecisionKind.of(request.observation(), request.legal()),
          request.legal(), "one.json/" + entry.getKey()));
    }
    int rounds = args.length > 3 ? Integer.parseInt(args[3]) : 3;
    allDecisions = args.length > 5 && args[5].equals("all");
    List<Decision> edges = new ArrayList<>();
    if (args.length > 4) {
      JsonObject extra = JsonParser.parseString(Files.readString(Path.of(args[4]))).getAsJsonObject();
      for (var entry : extra.entrySet()) {
        MjaiRequest request = MjaiRequest.read(entry.getValue().getAsJsonObject());
        edges.add(capture(request.observation(), EngineDecisionKind.of(request.observation(), request.legal()),
            request.legal(), "edge_requests.json/" + entry.getKey()));
      }
    }
    List<Decision> played = play(rounds);
    try (FrozenNetwork network = FrozenNetwork.load(Path.of(args[0]), Device.cpu());
        NDManager bf16Owner = NDManager.newBaseManager(Device.cpu(), "PyTorch")) {
      PrismNetwork bf16 = PrismNetwork.load(Path.of(args[0]), bf16Owner);
      dump(output.resolve("recorded.npz"), decisions, network, bf16);
      if (!edges.isEmpty()) dump(output.resolve("edges.npz"), edges, network, bf16);
      int batchSize = allDecisions ? 16 : 6;
      for (int start = 0, batch = 0; start < played.size(); start += batchSize, batch++) {
        dump(output.resolve(String.format("engine-%02d.npz", batch)),
            played.subList(start, Math.min(start + batchSize, played.size())), network, bf16);
      }
    }
    System.out.printf("exported %d decisions from recorded requests and %d seeded rounds%n",
        decisions.size() + edges.size() + played.size(), rounds);
  }

  private static Decision capture(PublicObservation observation, EngineDecisionKind kind,
      List<Action> legal, String origin) {
    if (legal.isEmpty()) throw new IllegalArgumentException("no legal action: " + origin);
    List<Action> copy = List.copyOf(legal);
    int base = WRITER.capture(observation, kind, copy, ARENA);
    // ObservationArena can grow. Give each captured decision its own immutable words.
    Observation view = new Observation().bind(ARENA.words(), base);
    long[] words = Arrays.copyOfRange(ARENA.words(), base, base + view.longs());
    return new Decision(new Observation().bind(words, 0), copy, origin);
  }

  private static List<Decision> play(int rounds) {
    List<Decision> selected = new ArrayList<>();
    Set<String> seen = new HashSet<>();
    for (int game = 0; game < rounds; game++) {
      GameEngine engine = new GameEngine(760L + game);
      HeuristicPlayer[] seats = {new HeuristicPlayer(), new HeuristicPlayer(), new HeuristicPlayer(), new HeuristicPlayer()};
      GameStepResult step = engine.stepHanchan();
      int point = 0;
      while (step instanceof GameStepResult.AwaitingDecisions || (allDecisions && step instanceof GameStepResult.RoundSettled)) {
        if (step instanceof GameStepResult.RoundSettled) { step = engine.stepHanchan(); continue; }
        GameStepResult.AwaitingDecisions awaiting = (GameStepResult.AwaitingDecisions) step;
        List<EngineDecisionSelection> actions = new ArrayList<>();
        for (EngineDecisionPoint decision : awaiting.decisions()) {
          List<Action> legal = decision.legalActions();
          String signature = decision.kind() + "/" + legal.stream().map(a -> a.type().toString()).distinct().sorted().toList();
          int events = engine.observation(decision.player()).events().size();
          boolean novel = seen.add(signature);
          if (allDecisions || novel || (point % 37 == 0 && legal.size() > 1)) {
            selected.add(capture(engine.observation(decision.player()), decision.kind(), legal,
                "seed=" + (760 + game) + "/point=" + point + "/events=" + events));
          }
          Action chosen = seats[decision.player()].selectAction(engine.getState(), decision.player(), legal);
          actions.add(new EngineDecisionSelection(decision.id(), chosen));
          point++;
        }
        step = engine.commitDecisions(actions);
      }
      System.out.printf("seed %d played %s, %d decisions, sampled %d total%n", 760 + game,
          allDecisions ? "one hanchan" : "one round", point, selected.size());
    }
    return selected;
  }

  private static void dump(Path file, List<Decision> decisions, FrozenNetwork network,
      PrismNetwork bf16) throws Exception {
    BatchPlan.Capacity capacity = new BatchPlan.Capacity(decisions.size(), decisions.size() * 128,
        decisions.size() * 192, decisions.size() * 32);
    HostBatch host = new HostBatch(capacity, ByteBuffer.allocateDirect(BatchPlan.maxBytes(capacity)));
    for (Decision decision : decisions) host.plan().add(decision.observation());
    host.plan().seal();
    Tokenizer tokenizer = new Tokenizer();
    InputWriter writer = new InputWriter();
    for (int r = 0; r < decisions.size(); r++) tokenizer.write(decisions.get(r).observation(), writer.bind(host, r));
    try (NDManager scope = network.newScope(); var mode = network.inference(); Npz npz = new Npz(file)) {
      StateExport.write(npz, scope, decisions.stream().map(Decision::observation).toList());
      if (!allDecisions) StateExport.writeScores(npz, scope, decisions.stream().map(Decision::observation).toList());
      NetworkInputs inputs = NetworkInputs.of(scope, network.newUploads(), host);
      BatchIndex index = inputs.index(Pass.inference(Precision.FLOAT32));
      for (Tensor tensor : Tensor.values()) {
        int count = host.plan().count(tensor.axis());
        int size = count * tensor.width() * tensor.element().bytes();
        byte[] raw = new byte[size];
        host.blob().get(host.plan().offset(tensor), raw);
        npz.write("RAW_" + tensor, "|u1", new long[]{size}, raw);
        npz.array(tensor.name(), inputs.get(tensor));
      }
      npz.array("RELATION_CODES", RelationClass.codes(inputs, index));
      npz.array("TOKEN_MASK", index.tokenMask.array());
      npz.array("TILE_RELATIONS", index.tileRelations.array());
      NDArray scores = network.scores(inputs);
      npz.array("SCORES", scores);
      NDArray bf16Scores = bf16.forward(new ParameterStore(scope, false), inputs,
          Pass.inference(Precision.BFLOAT16)).scores();
      npz.array("BF16_SCORES", bf16Scores);
      int width = (int) scores.getShape().get(1);
      float[] dense = scores.toFloatArray();
      float[] bf16Dense = bf16Scores.toFloatArray();
      float[] prior = new float[decisions.size() * width];
      int[] chosen = new int[decisions.size()];
      int[] bf16Chosen = new int[decisions.size()];
      List<Object> origins = new ArrayList<>();
      for (int r = 0; r < decisions.size(); r++) {
        int n = decisions.get(r).legal().size();
        int first = host.plan().firstAction(r);
        float[] shanten = new float[n], ukeire = new float[n];
        for (int a = 0; a < n; a++) {
          shanten[a] = host.priorShanten(first + a);
          ukeire[a] = host.priorUkeire(first + a);
        }
        float[] p0 = Prior.compute(decisions.get(r).legal(), shanten, ukeire, new PriorSettings(4, 0.05));
        System.arraycopy(p0, 0, prior, r * width, n);
        chosen[r] = Greedy.argmax(Arrays.copyOfRange(dense, r * width, r * width + n), p0, n);
        bf16Chosen[r] = Greedy.argmax(Arrays.copyOfRange(bf16Dense, r * width, r * width + n), p0, n);
        Map<String, Object> origin = new LinkedHashMap<>();
        origin.put("origin", decisions.get(r).origin());
        origin.put("legal", decisions.get(r).legal().stream().map(Object::toString).toList());
        origins.add(origin);
      }
      npz.array("PRIOR", scope.create(prior, new Shape(decisions.size(), width)));
      npz.array("CHOSEN", scope.create(chosen));
      npz.array("BF16_CHOSEN", scope.create(bf16Chosen));
      Map<String, Object> metadata = new LinkedHashMap<>();
      metadata.put("commit", "6a3698f");
      metadata.put("precision", "CPU FLOAT32 eager");
      metadata.put("decisions", origins);
      byte[] provenance = new Gson().toJson(metadata).getBytes(StandardCharsets.UTF_8);
      npz.write("PROVENANCE", "|u1", new long[]{provenance.length}, provenance);
    }
    System.out.println(file + " rows=" + decisions.size());
  }

  private static Map<String, Object> schema() {
    Map<String, Object> result = new LinkedHashMap<>();
    for (var pair : Map.of("ROUND", FieldPack.ROUND, "SEAT", FieldPack.SEAT, "TILE", FieldPack.TILE,
        "EVENT", FieldPack.EVENT, "TRANSITION", FieldPack.TRANSITION).entrySet()) {
      FieldPack pack = pair.getValue();
      result.put(pair.getKey(), Map.of("embedded", pack.embeddedColumns(), "offsets", pack.namespaceOffsets(), "flags", pack.flagColumns()));
    }
    Map<String, Object> tensors = new LinkedHashMap<>();
    for (Tensor tensor : Tensor.values()) tensors.put(tensor.name(), Map.of("axis", tensor.axis().name(),
        "element", tensor.element().name(), "width", tensor.width()));
    result.put("tensors", tensors);
    result.put("inputSchema", InputSchema.fingerprint());
    return result;
  }

  /** Minimal NPY v1 writer inside a standard ZIP, including raw HostBatch bytes. */
  static final class Npz implements AutoCloseable {
    private final ZipOutputStream zip;
    Npz(Path path) throws IOException { zip = new ZipOutputStream(Files.newOutputStream(path)); }
    void array(String name, NDArray array) throws IOException {
      DataType type = array.getDataType();
      if (type == DataType.BFLOAT16) { array(name, array.toType(DataType.FLOAT32, false)); return; }
      String descriptor = switch (type) {
        case UINT8 -> "|u1";
        case INT16 -> "<i2";
        case INT32 -> "<i4";
        case INT64 -> "<i8";
        case FLOAT32 -> "<f4";
        default -> throw new IllegalArgumentException("NPY dtype " + type);
      };
      ByteBuffer buffer = array.toByteBuffer();
      byte[] bytes = new byte[buffer.remaining()];
      buffer.get(bytes);
      write(name, descriptor, array.getShape().getShape(), bytes);
    }
    void write(String name, String dtype, long[] shape, byte[] bytes) throws IOException {
      String dimensions = Arrays.toString(shape).replace('[', '(').replace(']', ')');
      if (shape.length == 1) dimensions = "(" + shape[0] + ",)";
      String header = "{'descr': '" + dtype + "', 'fortran_order': False, 'shape': " + dimensions + ", }";
      int padding = (64 - (10 + header.length() + 1) % 64) % 64;
      header += " ".repeat(padding) + "\n";
      zip.putNextEntry(new ZipEntry(name + ".npy"));
      zip.write(new byte[]{(byte) 0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0,
          (byte) header.length(), (byte) (header.length() >> 8)});
      zip.write(header.getBytes(StandardCharsets.US_ASCII));
      zip.write(bytes);
      zip.closeEntry();
    }
    public void close() throws IOException { zip.close(); }
  }
}
