// SPDX-License-Identifier: GPL-3.0-only
package com.epsilon.prism.model;

import static com.epsilon.mahjong.rules.Variant.TENHOU_3P;
import com.epsilon.mahjong.rules.RoundStart;
import com.epsilon.mahjong.tile.Face;
import com.epsilon.prism.model.Constructed3P.Decision;
import com.epsilon.prism.model.Constructed3P.Scene;
import java.util.*;
import java.util.function.Consumer;

/** Isolate recipes, including construction/capture/coverage failures. Never repair a choice. */
final class Corpus3P {
  final List<Case> cases=new ArrayList<>();

  static final class Case {
    final String name;
    final List<Decision> rows=new ArrayList<>();
    final List<Map<String,Object>> endings=new ArrayList<>();
    final Map<String,Object> report=new LinkedHashMap<>();
    Scene scene;
    boolean passed;
    Case(String name) {this.name=name;report.put("scene",name);}
    Scene scene(String h0,String h1,String h2,String live,String replacements) {
      return scene(h0,h1,h2,live,replacements,RoundStart.first(TENHOU_3P),Face.M9);
    }
    Scene scene(String h0,String h1,String h2,String live,String replacements,RoundStart start) {
      return scene(h0,h1,h2,live,replacements,start,Face.M9);
    }
    Scene scene(String h0,String h1,String h2,String live,String replacements,RoundStart start,Face indicator) {
      return new Scene(h0,h1,h2,live,replacements,start,indicator,this);
    }
    void fail(String phase,Exception error) {
      passed=false;
      report.put("status","failed");report.put("phase",phase);
      report.put("error",error.getClass().getSimpleName()+": "+error.getMessage());
      report.put("captured_origins",rows.stream().map(Decision::origin).toList());
      report.put("exported_rows",0);
      report.put("decision_kind","UNAVAILABLE");report.put("legal_actions",List.of());
      report.put("stack",Arrays.stream(error.getStackTrace()).map(Object::toString).toList());
      if(scene!=null) {
        report.put("step_index",scene.step);
        report.put("recipe",scene.recipe);
        report.put("trace",scene.trace);
        report.put("refused_choice",error instanceof Constructed3P.ChoiceRefused ? scene.wanted : null);
        report.put("seat",scene.wantedSeat);
        report.put("requested_choices",scene.requested);
        report.put("before_attempt",scene.before);
        report.put("wall_counters",scene.before.get("wall_counters"));
        Object seats=scene.before.get("seats");
        if(seats instanceof List<?> states)for(Object item:states)
          if(item instanceof Map<?,?> state && Objects.equals(state.get("seat"),scene.wantedSeat))
            report.put("choice_seat_state",state);
        try {report.put("state",scene.snapshot());}
        catch(RuntimeException diagnostic) {report.put("diagnostic_error",diagnostic.toString());}
        Object offered=scene.before.get("offered_decisions");
        report.put("offered_decisions",offered);
        if(error instanceof Constructed3P.ChoiceRefused && offered instanceof List<?> slots) {
          report.put("decision_kind","ABSENT");report.put("legal_actions",List.of());
          for(Object item:slots)if(item instanceof Map<?,?> slot && Objects.equals(slot.get("seat"),scene.wantedSeat)) {
            report.put("decision_kind",slot.get("kind"));report.put("legal_actions",slot.get("legal_actions"));
          }
        }
      }
    }
  }

  void run(String name,Consumer<Case> recipe) {
    if(cases.stream().anyMatch(c -> c.name.equals(name)))throw new IllegalArgumentException("duplicate scene "+name);
    Case c=new Case(name);cases.add(c);
    try {
      recipe.accept(c);
      StateCoverage3P.verifyRows(c.rows);
      c.passed=true;c.report.put("status","passed");c.report.put("phase","constructed");
      c.report.put("steps",c.scene==null?0:c.scene.step);
      c.report.put("origins",c.rows.stream().map(Decision::origin).toList());
      c.report.put("trace",c.scene==null?List.of():c.scene.trace);
    } catch(Exception error) {c.fail("construction",error);}
  }
  List<Decision> decisions() {return cases.stream().filter(c -> c.passed).flatMap(c -> c.rows.stream()).toList();}
  boolean complete() {return cases.stream().allMatch(c -> c.passed);}
  void requireComplete() {
    if(!complete()) {summary();throw new IllegalStateException("constructed scenes failed; use --state for partial export diagnostics");}
  }
  void summary() {
    System.out.printf("%-4s %-58s %-9s %5s %5s %s%n","#","scene","status","rows","steps","failure");
    for(int i=0;i<cases.size();i++) {
      Case c=cases.get(i);String error=String.valueOf(c.report.getOrDefault("error",""));
      System.out.printf("%-4d %-58s %-9s %5d %5d %s%n",i,c.name,c.passed?"passed":"FAILED",
          c.passed?c.rows.size():0,c.scene==null?0:c.scene.step,error);
    }
    System.out.println("Tried "+cases.size()+" scenes; passed="+cases.stream().filter(c -> c.passed).count()+
        "; failed="+cases.stream().filter(c -> !c.passed).count()+"; captured decisions="+decisions().size()+
        "; exported decisions="+cases.stream().mapToInt(c -> (int)c.report.getOrDefault("exported_rows",0)).sum());
  }
}
