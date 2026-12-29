
from zipfile import ZipFile
from bs4 import BeautifulSoup
import xml.etree.cElementTree as et

import pandas as pd
import numpy as np

from tqdm import tqdm

import re,math,shlex,subprocess, nltk
from collections import defaultdict
from nltk.tokenize import RegexpTokenizer


def sent_end_correction(text):
    punkts = ['?', '.']
    tokens = text.split(' ')
    tokens = [token for token in tokens if len(token)>0]
    raw_arr = [tokens[0]]
    for i in range(1,len(tokens)):
        para_delim_loc = tokens[i].find('</p>')
        if ('</p>' in tokens[i]) and (tokens[i-1][-1] not in punkts) and (tokens[i][para_delim_loc-1] not in punkts):
            tokens[i] = tokens[i].replace('</p>',' .</p>')
        raw_arr.append(tokens[i])
    text = ' '.join(raw_arr)

    return text

def url_correction(text):
    raw_arr  = []
    count = 0
    for token in text.split(' '):
        if 'http' in token or 'https' in token:
            tmp = 'raw_url_text'
            count += 1
        else:
            tmp = token
        raw_arr.append(tmp)
    text = ' '.join(raw_arr)
    return text, count

def equation_search(text):
    if ('$' in text) or ('egin{align}' in text) or ('egin{equation}' in text):
        first_dollar = True
        begin_equation = False
        all_equations = []
        clean_text = []
        for token in text.split(' '):
            # print(token)

            if ('$' in token or not first_dollar) and (not begin_equation):

                if '$' in token and not first_dollar:
                    equation_list.append(token)
                    all_equations.append(' '.join(equation_list))
                    second_dollar_idx = token.rfind('$')
                    after_txt = token[second_dollar_idx+1:]

                    clean_text.append('big_equation'+after_txt)
                    first_dollar = True
                    continue

                if not first_dollar:
                    equation_list.append(token)
                
                if '$' in token and first_dollar:

                    if re.search(r'\$.+\$.+$', token):
                        # TODO: find second $ and take all chars after it
                        second_dollar_idx = token.rfind('$')
                        after_txt = token[second_dollar_idx+1:]
                        if len(token)>17:
                            all_equations.append(token)
                            clean_text.append('big_equation'+after_txt)
                        elif len(token)>12:
                            clean_text.append('small_equation'+after_txt)
                        else:
                            clean_text.append('variable'+after_txt)
                    elif re.search(r'\$.+\$$', token):
                        if len(token)>17:
                            all_equations.append(token)
                            clean_text.append('big_equation')
                        elif len(token)>12:
                            clean_text.append('small_equation')
                        else:
                            clean_text.append('variable')
                    

                    else:
                        equation_list = []
                        equation_list.append(token)
                        first_dollar = False
            elif ('egin{align}' in token) or ('egin{equation}' in token):
                equation_list = []
                equation_list.append(token)
                begin_equation = True

            elif begin_equation:
                equation_list.append(token)

                if ('nd{align}' in token) or ('nd{equation}' in token):
                    equation_list.append(token)
                    all_equations.append(' '.join(equation_list))

                    clean_text.append('big_equation')
                    begin_equation = False

            else:
                clean_text.append(token)

        return ' '.join(clean_text), all_equations
    
    else:
        return text, []



def bodyCleaning(text):

    text = sent_end_correction(text)
    output_dict = {}
    soup = BeautifulSoup(text,'lxml')
    total_len = len(str(soup))

    pre_code_list = soup.findAll('pre') ##Adding code keyword as well
    pre_code_len = sum(list(map(lambda x: len(str(x)),pre_code_list)))

    for tag in pre_code_list:
        tag.replace_with('code_snippet. ')
        # tag.decompose()

    code_list = soup.findAll('code') ##Adding code keyword as well
    code_len = pre_code_len + sum(list(map(lambda x: len(str(x)),code_list)))
    
    equation_list = soup.findAll('span',attrs={'class':'math'})
    equation_len = sum(list(map(lambda x: len(str(x)),equation_list)))

    url_list = soup.findAll('a')
    img_list = soup.findAll('img')
    blockquote_list = soup.findAll('blockquote')

    output_dict['CodeSnippet'] = 1 if len(code_list+pre_code_list)>0 else 0

    output_dict['ImageCheck'] = len(img_list)

    for tag in equation_list:
        tag.replace_with('equation. ')

    for tag in img_list:
        tag.replace_with('img_ref')

    ## removing tags where url is there in text
    for tag in url_list:
        if 'http' in tag.text:
            tag.replace_with('url_text')
        else:
            tag.replace_with('url_link '+tag.text)

    for tag in code_list:
        tag.replace_with('code_snippet. ')
        # tag.decompose()

    for tag in blockquote_list:
        tag.decompose()

    equation_body = ' '.join(re.sub(r'\n',' ',soup.text).split())
    equation_body, raw_url_count = url_correction(equation_body)
    wo_equation_body, new_equation_list = equation_search(equation_body)
    equation_len = equation_len+sum(list(map(lambda x: len(str(x)),new_equation_list)))

    output_dict['SemiProcessedBody'] =  wo_equation_body ##Adding extra space for \n
    output_dict['EquationSnippet'] = len(new_equation_list + equation_list)
    output_dict['RawUrlCount'] = raw_url_count

    if total_len > 0:
        output_dict['LOC_Percent'] = (code_len+equation_len)/total_len

    
    tokenizer = RegexpTokenizer(r'\w+')
    output_dict['ProcessedBody'] = ' '.join(tokenizer.tokenize(output_dict['SemiProcessedBody']))
    return output_dict


t = input("Enter the CQA folder downloaded from SE archieve (example::askubuntu.com)")

print("StackExchange Community:",t)

file = open('Raw_Data/{}/Posts.xml'.format(t), 'r')
tree = et.parse(file)


#%%
counter = 0

input_dict = []
userInterationCount = defaultdict(int)

date_format = '%Y-%m-%dT%H:%M:%S.%f'

for child in tqdm(tree.getroot()):
    output_dict = {}
    row = child.attrib
    
    # Text Cleaning using Beautful soup. Code snippet is removed using "pre" tag
    if 'OwnerUserId' in row and row['Body'] != '' and (row['PostTypeId'] == '1' or row['PostTypeId'] == '2'):

        cleaned_data = bodyCleaning(row['Body'])
        new_dicts = [row,cleaned_data]

        for dictionary in new_dicts:
            output_dict.update(dictionary)


        input_dict.append(output_dict)

        userInterationCount[row['OwnerUserId']]+=1

    counter+=1

        
df = pd.DataFrame(input_dict)

    
ProcessPost_Df = df[['Id', 'PostTypeId', 'OwnerUserId','AcceptedAnswerId','CreationDate','Score','ParentId','Title','Tags','SemiProcessedBody','ViewCount','AnswerCount']]
ProcessPost_Df.to_feather('Processed_Data/{}_ProcessedData.ft'.format(t))
