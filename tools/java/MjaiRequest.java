// Adapts MjaiRoundState.java and MjaiTiles.java, KoutaChan/Epsilon commit 6a3698f.
// Modified 2026-11-16 by EpsilonJAX contributors for fixture export. GPL-3.0-only.
package com.epsilon.client.riichi;

import com.epsilon.core.Action;
import com.epsilon.core.PublicObservation;
import com.epsilon.core.Tile;
import com.epsilon.core.TurnEvent;
import com.epsilon.engine.ActionGenerator;
import com.epsilon.engine.EngineActionBuffer;
import com.google.gson.*;
import java.util.*;

/** Retain the evaluator's legal-action order while replaying its MJAI history. */
public record MjaiRequest(PublicObservation observation, List<Action> legal) {
  public static MjaiRequest read(JsonObject request) {
    MjaiRoundState state = new MjaiRoundState(request.get("player_id").getAsInt());
    JsonArray events = new JsonArray();
    for (var event : request.getAsJsonArray("events")) events.add(event.toString());
    state.apply(events);
    // Optional raw engine fact for testing same-cycle and persistent furiten.
    if (request.has("temporary_furiten") && request.get("temporary_furiten").getAsBoolean())
      state.round().state().enterTemporaryFuriten(state.round().selfSeat());
    List<Action> legal = new ArrayList<>();
    if (!request.has("legal")) {
      ActionGenerator generator = new ActionGenerator();
      var game = state.round().state();
      if (game.getTurnEvent() instanceof TurnEvent.Draw draw) {
        generator.generateTurnActionsInto(legal, game, state.round().selfSeat(), draw);
      } else {
        generator.generateResponseActionsInto(legal, game, state.round().selfSeat(),
            (TurnEvent.ResponseSource) game.getTurnEvent());
      }
      return new MjaiRequest(game.publicObservation(state.round().selfSeat()), legal);
    }
    for (var value : request.getAsJsonArray("legal")) {
      JsonObject action = value.getAsJsonObject();
      if (action.get("type").getAsString().equals("reach")) {
        EngineActionBuffer discards = new EngineActionBuffer();
        new ActionGenerator().generateRiichiDahaiActionsInto(discards, state.round().selfTiles(),
            (TurnEvent.Draw) state.round().state().getTurnEvent());
        legal.addAll(discards);
        continue;
      }
      int tile = action.has("pai") ? MjaiTiles.parse(action.get("pai").getAsString()) : -1;
      boolean red = tile >= 0 && Tile.isAka(tile);
      int type = tile >= 0 ? Tile.typeOf(tile) : -1;
      boolean drawn = action.has("tsumogiri") && action.get("tsumogiri").getAsBoolean();
      Action decoded = switch (action.get("type").getAsString()) {
        case "dahai" -> Action.dahai(type, red, drawn);
        case "none" -> Action.pass();
        case "hora" -> action.get("target").getAsInt() == state.round().selfSeat()
            ? Action.tsumoAgari() : Action.ronAgari();
        case "ryukyoku" -> Action.kyushuKyuhai();
        case "pon" -> Action.pon(type, MjaiTiles.containsAka(action.getAsJsonArray("consumed"), false));
        case "daiminkan" -> Action.daiminkan(type);
        case "ankan" -> Action.ankan(Tile.typeOf(MjaiTiles.parse(action.getAsJsonArray("consumed").get(0).getAsString())));
        case "kakan" -> Action.kakan(type);
        case "chi" -> {
          JsonArray used = action.getAsJsonArray("consumed");
          int first = Math.min(type, Math.min(Tile.typeOf(MjaiTiles.parse(used.get(0).getAsString())),
              Tile.typeOf(MjaiTiles.parse(used.get(1).getAsString()))));
          yield Action.chiSequence(first, type, MjaiTiles.containsAka(used, false));
        }
        default -> throw new IllegalArgumentException("unsupported evaluator action " + action);
      };
      legal.add(decoded);
    }
    return new MjaiRequest(state.round().state().publicObservation(state.round().selfSeat()), legal);
  }
}
