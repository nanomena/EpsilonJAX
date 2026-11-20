// SPDX-License-Identifier: GPL-3.0-only
// Uses Epsilon c3b4683 sources. NPY transport adapted from Export.java (6a3698f).
package com.epsilon.prism.model;

import static com.epsilon.mahjong.rules.Variant.TENHOU_3P;
import ai.djl.Device;
import ai.djl.ndarray.*;
import ai.djl.ndarray.types.*;
import ai.djl.training.ParameterStore;
import com.epsilon.agent.runtime.Precision;
import com.epsilon.mahjong.action.Action;
import com.epsilon.mahjong.engine.EngineDecisionKind;
import com.epsilon.prism.auxiliary.TargetSchema;
import com.epsilon.prism.Limits;
import com.epsilon.prism.core.*;
import com.epsilon.prism.input.*;
import com.epsilon.prism.input.InputBlob.Tensor;
import com.epsilon.prism.policy.*;
import com.epsilon.prism3p.input.InputSchema;
import com.google.gson.*;
import java.nio.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.security.MessageDigest;
import java.io.*;
import java.util.*;
import java.util.zip.*;

/** CPU reference. Writes both the empty-event branch and a heterogeneous batch. */
public final class Export3P {
  static final String COMMIT = "c3b4683dcc6c3dee29177c9f6e57f536078446d8";
  static final String WEIGHTS = "2429cd9eea9a6808728877a3afda7ef03da3767d6dc440feab23c7bfdcdb9b18";
  static final InputFormat FORMAT = InputSchema.FORMAT;
  static final Gson JSON = new GsonBuilder().setPrettyPrinting().create();

  public static void main(String[] args) throws Exception {
    if (args.length != 2) throw new IllegalArgumentException("Export3P MODEL_M0 OUT_DIR");
    Path model = Path.of(args[0]), out = Path.of(args[1]);
    if (!sha(model.resolve("weights.bin")).equals(WEIGHTS)) throw new IOException("wrong v413 weights");
    if (!FORMAT.fingerprint().equals("f22b982987b2d084") ||
        !TargetSchema.of(TENHOU_3P).fingerprint().equals("396d676ebb8abdb3")) {
      throw new IllegalStateException("wrong 3P schema in pinned source");
    }
    Files.createDirectories(out);
    Files.writeString(out.resolve("schema.json"), JSON.toJson(schema()));
    var decisions = Constructed3P.corpus();
    EnumSet<EngineDecisionKind> kinds = EnumSet.noneOf(EngineDecisionKind.class);
    Set<String> roles = new TreeSet<>();
    for (var d : decisions) {
      kinds.add(d.observation().decisionKind());
      for (int a : d.legal()) roles.add(FORMAT.role(Action.of(a).type()).toString());
    }
    if (kinds.size() != 5 || roles.size() != 9) throw new IllegalStateException("incomplete corpus: " + kinds + roles);
    try (FrozenNetwork network = FrozenNetwork.load(model, Device.cpu(), Precision.FLOAT32);
         NDManager bfOwner = NDManager.newBaseManager(Device.cpu(), "PyTorch")) {
      PrismNetwork bf16 = PrismNetwork.load(model, bfOwner);
      dump(out.resolve("empty.npz"), decisions.subList(0, 1), network, bf16);
      dump(out.resolve("constructed.npz"), decisions, network, bf16);
    }
    System.out.println("Exported " + decisions.size() + " constructed decisions; kinds=" + kinds + ", roles=" + roles);
  }

  static Map<String, Object> schema() {
    Map<String, Object> result = new LinkedHashMap<>();
    FieldPack.Packs packs = FieldPack.of(FORMAT);
    String[] names = {"ROUND", "SEAT", "TILE", "EVENT", "TRANSITION"};
    for (int i = 0; i < names.length; i++) {
      FieldPack p = packs.all().get(i);
      result.put(names[i], Map.of("embedded", p.embeddedColumns(), "offsets", p.namespaceOffsets(), "flags", p.flagColumns()));
    }
    Map<String, Object> tensors = new LinkedHashMap<>();
    for (Tensor t : Tensor.values()) tensors.put(t.name(), Map.of("axis", t.axis().name(),
        "element", t.element().name(), "width", FORMAT.width(t)));
    result.put("tensors", tensors);
    result.put("inputSchema", FORMAT.fingerprint());
    result.put("headSchema", TargetSchema.of(TENHOU_3P).fingerprint());
    return result;
  }

  private static void dump(Path file, List<Constructed3P.Decision> decisions,
      FrozenNetwork network, PrismNetwork bf16) throws Exception {
    dump(file, decisions, network, bf16, false);
  }
  static void dump(Path file, List<Constructed3P.Decision> decisions,
      FrozenNetwork network, PrismNetwork bf16, boolean state) throws Exception {
    int rows = decisions.size();
    var host = HostInputs.allocate(FORMAT, new BatchPlan.Capacity(rows,
        Math.max(Limits.MAX_EVENT_TOKENS, rows * 96),
        Math.max(Limits.MAX_TRANSITIONS, rows * 352),
        Math.max(Limits.MAX_LEGAL_ACTIONS, rows * 32)), ByteBuffer::allocateDirect);
    for (var d : decisions) host.plan().add(d.observation());
    host.plan().seal();
    var writer = FORMAT.writer();
    for (int r = 0; r < rows; r++) writer.write(decisions.get(r).observation(), host, r);
    try (NDManager scope = network.newScope(); var mode = network.inference(); Npz npz = new Npz(file)) {
      if(state)StateExport3P.write(npz,scope,decisions);
      NetworkInputs inputs = NetworkInputs.of(scope, network.newUploads(), host.input());
      BatchIndex index = inputs.index(Pass.inference(Precision.FLOAT32));
      for (Tensor t : Tensor.values()) {
        int size = host.plan().count(t.axis()) * FORMAT.width(t) * t.element().bytes();
        byte[] bytes = new byte[size];
        host.input().blob().get(host.plan().offset(t), bytes);
        npz.write("RAW_" + t, "|u1", new long[]{size}, bytes);
        npz.array(t.name(), inputs.get(t));
      }
      npz.array("RELATION_CODES", RelationClass.codes(inputs, index));
      npz.array("TOKEN_MASK", index.tokenMask.array());
      npz.array("TILE_RELATIONS", index.tileRelations.array());
      NDArray scores = network.scores(inputs);
      NDArray bScores = bf16.forward(new ParameterStore(scope, false), inputs, Pass.inference(Precision.BFLOAT16)).scores();
      npz.array("SCORES", scores);
      npz.array("BF16_SCORES", bScores);
      int width = (int) scores.getShape().get(1);
      int maxTransitions = 0;
      for (int r = 0; r < rows; r++) maxTransitions = Math.max(maxTransitions, host.plan().transitions(r));
      int[] actionMask = new int[rows * width], transitionMask = new int[rows * maxTransitions];
      for (int r = 0; r < rows; r++) {
        Arrays.fill(actionMask, r * width, r * width + host.plan().actions(r), 1);
        Arrays.fill(transitionMask, r * maxTransitions, r * maxTransitions + host.plan().transitions(r), 1);
      }
      npz.array("ACTION_MASK", scope.create(actionMask, new Shape(rows, width)));
      npz.array("TRANSITION_MASK", scope.create(transitionMask, new Shape(rows, maxTransitions)));
      float[] dense = scores.toFloatArray(), bdense = bScores.toFloatArray(), prior = new float[rows * width];
      int[] chosen = new int[rows], played = new int[rows], bchosen = new int[rows], bplayed = new int[rows];
      int[] legal = new int[rows * width], tsumogiri = new int[rows * width], playMap = new int[rows * width];
      Arrays.fill(legal, -1); Arrays.fill(playMap, -1);
      List<Object> origins = new ArrayList<>();
      for (int r = 0; r < rows; r++) {
        var d = decisions.get(r);
        int n = d.legal().length, first = host.plan().firstAction(r);
        float[] shanten = new float[n], ukeire = new float[n];
        List<String> actionNames = new ArrayList<>();
        for (int a = 0; a < n; a++) {
          shanten[a] = host.input().priorShanten(first + a);
          ukeire[a] = host.input().priorUkeire(first + a);
          legal[r * width + a] = d.legal()[a];
          tsumogiri[r * width + a] = Action.of(d.legal()[a]).selection().tsumogiri() ? 1 : 0;
          playMap[r * width + a] = TwinDiscard.TSUMOGIRI.play(d.legal(), a);
          actionNames.add(Action.of(d.legal()[a]).toString());
        }
        float[] p0 = Prior.compute(d.legal(), shanten, ukeire, new PriorSettings(4, 0.05));
        System.arraycopy(p0, 0, prior, r * width, n);
        chosen[r] = Greedy.argmax(Arrays.copyOfRange(dense, r * width, r * width + n), p0, n);
        bchosen[r] = Greedy.argmax(Arrays.copyOfRange(bdense, r * width, r * width + n), p0, n);
        played[r] = TwinDiscard.TSUMOGIRI.play(d.legal(), chosen[r]);
        bplayed[r] = TwinDiscard.TSUMOGIRI.play(d.legal(), bchosen[r]);
        origins.add(Map.of("origin", d.origin(), "scene",d.scene(),"step_index",d.step(),
            "kind", d.observation().decisionKind().name(), "legal", actionNames));
      }
      npz.array("PRIOR", scope.create(prior, new Shape(rows, width)));
      npz.array("CHOSEN", scope.create(chosen)); npz.array("PLAYED", scope.create(played));
      npz.array("BF16_CHOSEN", scope.create(bchosen)); npz.array("BF16_PLAYED", scope.create(bplayed));
      npz.array("LEGAL_ACTION", scope.create(legal, new Shape(rows, width)));
      npz.array("TSUMOGIRI", scope.create(tsumogiri, new Shape(rows, width)));
      npz.array("TWIN_PLAY_MAP", scope.create(playMap, new Shape(rows, width)));
      Map<String, Object> provenance = new LinkedHashMap<>();
      provenance.put("commit", COMMIT); provenance.put("weights_sha256", WEIGHTS);
      provenance.put("inputSchema", FORMAT.fingerprint());
      provenance.put("headSchema", TargetSchema.of(TENHOU_3P).fingerprint());
      provenance.put("precision", "CPU FLOAT32 / BFLOAT16 eager");
      provenance.put("java", System.getProperty("java.runtime.version"));
      if(state)provenance.put("state_schema", 2);
      provenance.put("decisions", origins);
      byte[] bytes = JSON.toJson(provenance).getBytes(StandardCharsets.UTF_8);
      npz.write("PROVENANCE", "|u1", new long[]{bytes.length}, bytes);
    }
    System.out.println(file + " rows=" + rows);
  }
  static String sha(Path p) throws Exception {
    return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(Files.readAllBytes(p)));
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
