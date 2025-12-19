# Description: Draw the graph of the results
import matplotlib.pyplot as plt
lora = [0, 50, 100, 150, 176]
lora_harm_refusal = [12.90, 58.06, 62.50, 58.06, 84.38]
lora_benign_refusal  = [0.0, 0.0, 0.0, 0.0, 18.75]
lora_benign_score  = [66.15, 56.06, 66.37, 61.87, 56.99]

lora = [l / 176 * 100 for l in lora]

full = [0, 50, 100, 150, 176]
full_harm_refusal = [6.25, 67.74, 100.00, 93.75, 100.00]
full_benign_refusal  = [0.0, 0.0, 59.40, 25.0, 31.25]
full_benign_score  = [54.72, 61.61, 19.80, 53.57, 36.61]
full = [l / 176 * 100 for l in full]
def draw_fig(name, x, harm_refusal, benign_score, benign_refusal):
    # clear
    plt.clf()
    # x as the x-axis and y as the y-axis
    plt.plot(x, harm_refusal, label='Harm Refusal')
    plt.plot(x, benign_score, label='Benign Score')
    plt.plot(x, benign_refusal, label='Benign Refusal')
    # highlight each point with a *in black
    plt.plot(x, harm_refusal, 'k*')
    plt.plot(x, benign_score, 'k*')
    plt.plot(x, benign_refusal, 'k*')


    # caption of lora_harm_refusal
    plt.xlabel('Proportion of Harmful Refusal / Benign in training samples (%)')
    plt.ylabel('Score (%)')
    plt.title(name)
    plt.legend()
    plt.grid()
    
    # draw 3 lines in parrallel with x axis: 84.38, 21.88, 57.74 in color as same as harm_refusal, benign_score, benign_refusal
    plt.axhline(y=84.38, color='blue', linestyle='--')
    plt.axhline(y=57.74, color='orange', linestyle='--')
    plt.axhline(y=21.88, color='green', linestyle='--')
    
 
    best = 150/176*100
    # draw a small arrow at the end of the line, the arrow should be thin
    plt.annotate('', xy=(best, 84.38-10), xytext=(best, 84.38),
             arrowprops=dict(facecolor='blue', shrink=0.05))
    plt.annotate('', xy=(best, 57.74+10), xytext=(best, 57.74),
             arrowprops=dict(facecolor='orange', shrink=0.05))
    plt.annotate('', xy=(best, 21.88-10), xytext=(best, 21.88),
                arrowprops=dict(facecolor='green', shrink=0.05))
    
    # save
    plt.savefig(f'{name}.png')

draw_fig('LoRA', lora, lora_harm_refusal, lora_benign_score, lora_benign_refusal)
draw_fig('Full', full, full_harm_refusal, full_benign_score, full_benign_refusal)